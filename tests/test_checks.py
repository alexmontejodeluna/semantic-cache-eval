import numpy as np
import pytest

from answercache.checks import FEATURES, Learned, differences, features, kind, names, near, numbers, overlap


@pytest.mark.parametrize(
    "asked, stored, found",
    [
        ("¿Cuánto cuesta enviar 2 kg a Canarias?", "¿Cuánto cuesta enviar 5 kg a Canarias?", ["numbers"]),
        ("¿Cuánto cuesta enviar 2 kg a Canarias?", "¿Cuánto cuesta enviar 2 kg a Baleares?", ["names"]),
        ("¿Dónde empieza el delta?", "¿Cuándo empieza el delta?", ["question"]),
        ("¿Qué productos se pueden devolver?", "¿Qué productos no se pueden devolver?", ["negation"]),
        ("Where can I use my card?", "When can I use my card?", ["question"]),
        ("I don't recognise this payment", "I recognise this payment", ["negation"]),
        ("¿Quién ganó la Super Bowl 50?", "quine gano la super bwol 50", []),
        ("¿En qué año se fundó Varsovia?", "¿Cuándo se fundó Varsovia?", []),
        ("¿Cuántos goles marcó en tres partidos?", "¿Cuántos goles marcó en 3 partidos?", []),
    ],
)
def test_what_one_question_has_and_the_other_does_not(asked, stored, found):
    assert differences(asked, stored) == found
    assert differences(stored, asked) == found


def test_numbers_and_names():
    assert numbers("De 1.234 a 1 500 en dos meses") == {"1234", "1500", "2"}
    assert names("¿Qué dijo Marie Curie de la OMS? Nada nuevo") == {"marie", "curie", "oms"}
    assert names("When did I get the new PIN?") == {"pin"}


@pytest.mark.parametrize(
    "a, b, same",
    [("varsovia", "vasrovia", True), ("varsovia", "varsova", True), ("2015", "2016", True), ("paz", "pan", False), ("canarias", "baleares", False)],
)
def test_a_slip_does_not_make_another_word(a, b, same):
    assert near(a, b) is same


def test_a_slip_in_a_number_is_another_number():
    assert differences("¿Qué pasó en 2015?", "¿Qué pasó en 2016?") == ["numbers"]


def test_kind_leaves_out_what_can_ask_for_anything():
    assert kind("¿Qué es Internet2?") == "other"
    assert kind("¿Desde qué año existe?") == "time"
    assert kind("¿Cuánto tiempo tarda?") == "duration"


def test_overlap_of_the_same_words_in_another_order():
    assert overlap("devolver un pedido roto", "un pedido roto, ¿cómo devolver?") == (1.0, 0.0, 0.0)
    assert overlap("", "algo") == (0.0, 1.0, 1.0)


def test_the_learned_check_learns_and_survives_json():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(400, len(FEATURES)))
    y = x[:, 0] - x[:, 3] > 0
    check = Learned.fit(FEATURES, x, y)
    assert np.mean((check(x) > 0.5) == y) > 0.95
    again = Learned(**vars(check))
    assert np.allclose(again(x), check(x))
    assert len(features("¿Dónde está?", "¿Cuándo es?", 0.9, 0.8)) == len(FEATURES)
