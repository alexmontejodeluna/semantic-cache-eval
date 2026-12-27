import numpy as np
import pytest

from answercache.cache import AnswerCache, CodeCheck, Scope, personal
from answercache.text import words


def encode(text: str) -> np.ndarray:
    """A toy encoder: letters and words in a few hundred buckets. Similar texts get similar vectors."""
    v = np.zeros(512, dtype=np.float32)
    for w in words(text):
        for i in range(len(w)):
            v[sum(ord(c) * 31**k for k, c in enumerate(w[i:i + 3])) % 512] += 1
    return v / max(1e-9, float(np.linalg.norm(v)))


class Clock:
    now = 1000.0

    def __call__(self):
        return self.now


@pytest.fixture
def cache():
    return AnswerCache(encode, CodeCheck(0.6), ttl=100, floor=0.3, clock=Clock())


SHOP = Scope("shop")


def test_same_words_and_other_words(cache):
    cache.store("¿Cuánto tarda un envío a Canarias?", "Cuatro días.", SHOP)
    assert cache.find("cuanto tarda un envio a canarias", SHOP).why == ["same words"]
    assert cache.find("¿Cuánto tarda en llegar un envío a Canarias?", SHOP).answer == "Cuatro días."
    other = cache.find("¿Cuánto tarda un envío a Baleares?", SHOP)
    assert other.answer is None and other.why == ["names"] and other.similarity > 0.6


@pytest.mark.parametrize("other", [Scope("bank"), Scope("shop", audience="staff"), Scope("shop", documents="v2"), Scope("shop", assistant="other prompt")])
def test_nobody_gets_an_answer_from_another_scope(cache, other):
    cache.store("¿Qué descuento máximo hay?", "El 40%, solo para empleados.", other)
    assert cache.find("¿Qué descuento máximo hay?", SHOP).answer is None


def test_a_question_about_oneself_is_never_shared(cache):
    question = "¿Cuál es mi saldo?"
    cache.store(question, "1.200 €", SHOP, user="ana")
    assert cache.find(question, SHOP, user="ana").answer == "1.200 €"
    assert cache.find(question, SHOP, user="luis").answer is None
    assert cache.find(question, SHOP).answer is None
    assert cache.store(question, "300 €", SHOP) is None  # nobody to keep it for


@pytest.mark.parametrize("text", ["¿Dónde está mi pedido?", "Where is my card?", "pedido de ana@example.com",
                                  "IBAN ES00 1111 2222 3333 4444 5555", "llama al 600 000 000"])
def test_personal(text):
    assert personal(text)


@pytest.mark.parametrize("text", ["¿Cuánto cuesta un envío?", "¿Quién ganó en 2015?", "How long does a transfer take?", "¿Qué mínimo tiene un pedido?"])
def test_not_personal(text):
    assert not personal(text)


def test_without_a_tenant_nothing_is_kept_or_found(cache):
    assert cache.store("¿Qué es esto?", "Algo.", Scope("")) is None
    assert cache.find("¿Qué es esto?", Scope("")).why == ["no tenant"]


def test_answers_expire_and_can_be_forgotten(cache):
    a = cache.store("¿Cuánto cuesta el envío?", "4 €", SHOP)
    assert cache.find("¿Cuánto cuesta el envío?", SHOP).id == a
    assert cache.forget(a) and not cache.forget(a)
    assert cache.find("¿Cuánto cuesta el envío?", SHOP).answer is None
    cache.store("¿Cuánto cuesta el envío?", "5 €", SHOP)
    cache.clock.now += 101
    assert cache.find("¿Cuánto cuesta el envío?", SHOP).answer is None
    assert cache.purge() == 1


def test_it_survives_a_restart(tmp_path):
    AnswerCache(encode, path=tmp_path / "a.db").store("¿Qué horario hay?", "De 9 a 5.", SHOP)
    assert AnswerCache(encode, path=tmp_path / "a.db").find("que horario hay", SHOP).answer == "De 9 a 5."
