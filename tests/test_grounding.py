from docqa.app import cited_answer, create_app
from docqa.content import chunk_pages
from docqa.model import (
    Claim, EvidenceSelection, GeneratedAnswer, ModelUnavailable, Ollama,
    accepts_span, candidate_sentences, selected_answer, vector_literal,
)
from docqa.store import Hit, fuse
import json
import pytest


def test_chunking_keeps_page_numbers_and_exact_offsets():
    pages = ["Archive access requires a blue permit. " * 10, "", "Library hours are eight to six."]
    chunks = chunk_pages(pages, size=90, overlap=15)
    assert {chunk.page for chunk in chunks} == {1, 3}
    for chunk in chunks:
        assert pages[chunk.page - 1][chunk.start:chunk.start + len(chunk.body)] == chunk.body
        assert len(chunk.body) <= 90


def test_rejects_invalid_embedding_payload():
    for vector in ([1], [0] * 384, [float("nan")] + [1] * 383):
        with pytest.raises(ModelUnavailable):
            vector_literal(vector)
    assert vector_literal([1] + [0] * 383).startswith("[1,0,")


def test_fusion_rewards_passages_found_by_both_modes():
    a, b, c = [Hit(i, f"Document {i}", 1, 0, "Text", 0.5) for i in range(3)]
    results = fuse([a, b], [c, b], 3)
    assert results[0].id == b.id
    assert {x.id for x in results} == {0, 1, 2}


def test_exact_quote_yields_citation_including_page_and_chunk():
    evidence = [Hit(17, "Library guide", 2, 31, "Keep the requested book for 4 calendar days.", 0.75)]
    proposal = GeneratedAnswer(claims=[Claim(statement="Keep it for 4 days.", source=1,
        quote="for 4 calendar days.")])
    result = cited_answer(proposal, evidence)
    assert result["answer"] == "Keep it for 4 days. [1]"
    assert result["claims"][0]["citation"]["page"] == 2
    assert result["claims"][0]["citation"]["chunk_id"] == 17


@pytest.mark.parametrize("source,quote", [(3, "4 calendar days"), (1, "7 calendar days")])
def test_invalid_citations_cause_abstention(source, quote):
    evidence = [Hit(17, "Library guide", 2, 0, "Keep the requested book for 4 calendar days.", 0.75)]
    model = GeneratedAnswer(claims=[Claim(statement="Keep it.", source=source, quote=quote)])
    assert cited_answer(model, evidence)["abstained"]


def test_openapi_lists_pdf_upload():
    spec = create_app().openapi()["paths"]["/documents/pdf"]["post"]["requestBody"]
    assert spec["content"]["application/pdf"]["schema"]["format"] == "binary"


def test_selected_sentence_preserves_source_and_decimal():
    candidates = candidate_sentences(["Drop off before noon.", "It costs $12.50. Bring your card."])
    answer = selected_answer(EvidenceSelection(sentence=2), candidates)
    assert answer.claims == [Claim(statement="It costs $12.50.", source=2, quote="It costs $12.50.")]


@pytest.mark.parametrize("sentence_id", [0, 2])
def test_empty_or_out_of_range_selection_discards_the_answer(sentence_id):
    candidates = [(1, "Books are held for four days.")]
    answer = selected_answer(EvidenceSelection(sentence=sentence_id), candidates)
    assert answer.claims == []


def test_ranked_answer_keeps_citation_identity_and_rejects_weak_evidence(monkeypatch):
    model = Ollama("http://unused", "embedding-test", "chat-test")
    question_vector = [1.0, 0.0] + [0.0] * 382
    weak_vector = [0.0, 1.0] + [0.0] * 382
    strong_vector = [0.8, 0.6] + [0.0] * 382
    passages = ["Returned items are stored in boxes.", "The return window is 14 days."]

    def embed_sentences(texts):
        assert texts == passages
        return [weak_vector, strong_vector]

    monkeypatch.setattr(model, "embeddings", embed_sentences)
    answer, score = model.rank_evidence("How long do I have to return it?", passages, 0.7, question_vector)
    assert score == pytest.approx(0.8)
    assert answer.claims == [Claim(statement=passages[1], source=2, quote=passages[1])]
    abstention, _ = model.rank_evidence("How long do I have to return it?", passages, 0.9, question_vector)
    assert abstention.claims == []


@pytest.mark.parametrize("span, valid", [
    ("14   days", True),
    ("4 days", False),
    ("25 days", False),
    ("", False),
    (".", False),
])
def test_verification_requires_a_verbatim_span_with_word_boundaries(span, valid):
    assert accepts_span(span, "The return window is 14 days.") is valid


@pytest.mark.parametrize("span", ["14 days", "25 days", ""])
def test_verifier_never_replaces_the_cited_sentence(monkeypatch, span):
    model = Ollama("http://unused", "embedding-test", "chat-test")
    sentence = "The return window is 14 days."
    proposal = GeneratedAnswer(claims=[Claim(statement=sentence, source=1, quote=sentence)])

    def respond(route, payload):
        assert route == "/api/chat"
        assert sentence in payload["messages"][-1]["content"]
        return {"message": {"content": json.dumps({"span": span})}}

    monkeypatch.setattr(model, "_post", respond)
    result = model.verify_evidence("What is the return window?", proposal)
    assert result == (proposal if span == "14 days" else None)


@pytest.mark.parametrize("reply, expected_source", [
    ({"sentence": 2, "span": "blue bin"}, 3),
    ({"sentence": 2, "span": "red bin"}, None),
    ({"sentence": 3, "span": "green bin"}, None),
    ({"sentence": 0, "span": ""}, None),
])
def test_shortlist_preserves_original_source_and_checks_selected_span(monkeypatch, reply, expected_source):
    model = Ollama("http://unused", "embedding-test", "chat-test")
    candidates = [(2, "The red bin is outside."),
                  (1, "The red bin is outside."),
                  (3, "Take glass to the blue bin."),
                  (4, "Take cardboard to the green bin.")]
    scores = [(1, 0.91), (2, 0.88), (3, 0.80), (4, 0.20)]
    monkeypatch.setattr(model, "score_evidence", lambda *args: (candidates, scores))

    def respond(route, payload):
        assert route == "/api/chat"
        evidence = json.loads(payload["messages"][-1]["content"])["sentences"]
        assert evidence == {"1": candidates[0][1], "2": candidates[2][1]}
        return {"message": {"content": json.dumps(reply)}}

    monkeypatch.setattr(model, "_post", respond)
    result, score = model.answer_from_shortlist("Where does glass go?", [], 0.40, None)
    if expected_source is None:
        assert result is None and score == 0.91
    else:
        assert score == 0.80
        assert result.claims == [Claim(statement=candidates[2][1], source=expected_source, quote=candidates[2][1])]


def test_shortlist_skips_chat_when_every_candidate_is_below_cutoff(monkeypatch):
    model = Ollama("http://unused", "embedding-test", "chat-test")
    monkeypatch.setattr(model, "score_evidence", lambda *args: ([(1, "A sentence.")], [(1, 0.2)]))

    def unexpected_chat(*args):
        pytest.fail("No eligible evidence should skip chat")

    monkeypatch.setattr(model, "_post", unexpected_chat)
    assert model.answer_from_shortlist("A question?", [], 0.4, None) == (None, 0.2)


def test_fallback_keeps_a_verified_primary_without_calling_the_shortlist(monkeypatch):
    model = Ollama("http://unused", "embedding-test", "chat-test")
    sentence = "Bottles go in the blue bin."
    monkeypatch.setattr(model, "score_evidence", lambda *args: ([(2, sentence)], [(1, 0.9)]))
    monkeypatch.setattr(model, "verify_evidence", lambda question, proposal: proposal)

    def unexpected_chat(*args):
        pytest.fail("Accepted primary evidence should bypass the shortlist")

    monkeypatch.setattr(model, "_post", unexpected_chat)
    result, score = model.answer_from_shortlist("Where do bottles go?", [], 0.4, None, verify_first=True)
    assert score == 0.9
    assert result.claims == [Claim(statement=sentence, source=2, quote=sentence)]
