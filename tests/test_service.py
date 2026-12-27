import pytest
from fastapi.testclient import TestClient
from test_cache import encode

from answercache.cache import AnswerCache, CodeCheck
from answercache.service import cacheable, create_app

HEAD = {"X-Tenant": "shop"}


class Upstream:
    calls = 0

    def __call__(self, body):
        self.calls += 1
        return {"choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": f"Answer {self.calls}"}}]}


@pytest.fixture
def world():
    up = Upstream()
    return up, TestClient(create_app(AnswerCache(encode, CodeCheck(0.6), floor=0.3), up))


def ask(client, question, head=HEAD, **more):
    messages = [{"role": "system", "content": "s"}, {"role": "user", "content": question}]
    r = client.post("/v1/chat/completions", json={"model": "m", "messages": messages, **more}, headers=head)
    return r.json()["choices"][0]["message"]["content"], r.headers["X-Answer-Cache"], r.headers


def test_hit_miss_and_why(world):
    up, client = world
    assert ask(client, "¿Cuánto tarda un envío a Canarias?")[:2] == ("Answer 1", "miss")
    assert ask(client, "¿Cuánto tarda en llegar un envío a Canarias?")[:2] == ("Answer 1", "hit")
    text, result, head = ask(client, "¿Cuánto tarda un envío a Baleares?")
    assert (text, result, head["X-Answer-Cache-Why"], up.calls) == ("Answer 2", "miss", "names", 2)
    assert 'result="hit"} 1' in client.get("/metrics").text


def test_a_wrong_answer_can_be_reported(world):
    _, client = world
    ask(client, "¿Qué horario hay?")
    id = ask(client, "¿Qué horario hay?")[2]["X-Answer-Cache-Id"]
    assert client.delete(f"/answers/{id}").json() == {"forgotten": True}
    assert ask(client, "¿Qué horario hay?")[1] == "miss"


@pytest.mark.parametrize("head", [{}, {**HEAD, "X-Answer-Cache": "bypass"}])
def test_without_a_tenant_or_on_request_the_model_always_answers(world, head):
    up, client = world
    assert [ask(client, "¿Qué horario hay?", head)[1] for _ in range(2)] == ["bypass", "bypass"] and up.calls == 2


def test_another_prompt_or_permission_does_not_share(world):
    _, client = world
    ask(client, "¿Qué horario hay?")
    assert ask(client, "¿Qué horario hay?", {**HEAD, "X-Audience": "staff"})[1] == "miss"
    assert ask(client, "¿Qué horario hay?", {**HEAD, "X-Documents": "2027-01"})[1] == "miss"
    assert ask(client, "¿Qué horario hay?", max_tokens=5)[1] == "miss"


@pytest.mark.parametrize(
    "body",
    [
        {"messages": [{"role": "user", "content": "a"}, {"role": "assistant", "content": "b"}, {"role": "user", "content": "¿Y a Baleares?"}]},
        {"messages": [{"role": "user", "content": "a"}], "tools": [{}]},
        {"messages": [{"role": "user", "content": "a"}], "stream": True},
        {"messages": [{"role": "user", "content": "a"}], "temperature": 0.9},
        {"messages": [{"role": "user", "content": [{"type": "image_url"}]}]},
        {},
    ],
)
def test_what_depends_on_more_than_the_question_is_not_cached(body):
    assert cacheable(body) == ""


def test_an_answer_cut_short_is_not_kept():
    client = TestClient(create_app(AnswerCache(encode), lambda body: {"choices": [{"finish_reason": "length", "message": {"content": "Hal"}}]}))
    assert [ask(client, "¿Qué horario hay?")[1] for _ in range(2)] == ["miss", "miss"]


def test_the_audit_asks_the_model_about_some_hits():
    up = Upstream()
    client = TestClient(create_app(AnswerCache(encode), up, audit=0.1, draw=lambda: 0.05))
    ask(client, "¿Qué horario hay?")
    assert ask(client, "¿Qué horario hay?")[1] == "audit" and up.calls == 2
