import sys

import pytest

from src.utils.keyword_extractor import VietnameseKeywordExtractor, load_stopwords

TEXT = "hôm_nay tôi đi học ở trường đại_học bách_khoa và gặp bạn_bè rất vui"


@pytest.fixture(scope="module")
def extractor():
    return VietnameseKeywordExtractor(max_keywords=10)


@pytest.mark.parametrize("text", ["", "   "])
def test_blank_text_gives_no_keywords(extractor, text):
    assert extractor.extract(text) == []


def test_keywords_have_no_underscores(extractor):
    keywords = extractor.extract(TEXT, n=5)
    assert 0 < len(keywords) <= 5
    assert not any("_" in kw for kw in keywords)


def test_n_is_clamped_to_at_least_three(extractor):
    assert len(extractor.extract(TEXT, n=1)) == 3


def test_segmented_compounds_stay_whole(extractor):
    assert {"đại học", "bách khoa"} <= set(extractor.extract(TEXT))
    text = "hợp_tác_xã nông_nghiệp ở quê tôi vừa nhận giải_thưởng , cả làng vui vì hợp_tác_xã làm ăn tốt"
    keywords = extractor.extract(text)
    assert "hợp tác xã" in keywords
    assert not {"hợp", "tác", "xã"} & set(keywords)


def test_stopwords_are_never_keywords(extractor):
    text = "Hôm_nay mình được đi chơi với bạn_bè , rồi lại về nhà ăn cơm . Mình thấy hơi mệt vl !"
    keywords = extractor.extract(text, n=10)
    assert keywords
    assert not {"hôm nay", "mình", "được", "đi", "rồi", "lại", "thấy", "hơi", "vl"} & set(keywords)


def test_short_words_and_kept_emotion_words_are_keywords(extractor):
    keywords = extractor.extract("Mẹ ốm nặng , bố đi công_tác . Mình sợ và nhớ nhà .", n=10)
    assert {"mẹ", "ốm", "bố", "sợ", "nhớ"} <= set(keywords)


def test_keywords_are_lowercase(extractor):
    keywords = extractor.extract("Mình được 9 điểm môn Toán , về nhà Mẹ khen .", n=10)
    assert "toán" in keywords
    assert all(kw == kw.lower() for kw in keywords)


def test_stopword_list_is_adjusted_for_diaries():
    stopwords = load_stopwords()
    assert {"được", "mình", "hôm_nay", "lắm", "hơi", "vl"} <= stopwords
    assert not {"nhớ", "thích", "bất_ngờ"} & stopwords


def test_dedup_limit_reaches_yake(extractor):
    assert extractor.extractor.config["dedup_lim"] == 0.5


def test_n_is_capped_at_max_keywords():
    assert len(VietnameseKeywordExtractor(max_keywords=4).extract(TEXT, n=10)) == 4


@pytest.mark.parametrize("text", ["! ! !", "😭 😭", "12 / 05", "..."])
def test_text_without_words_gives_no_keywords(extractor, text):
    assert extractor.extract(text) == []


def test_missing_yake_says_how_to_install(monkeypatch):
    monkeypatch.setitem(sys.modules, "yake", None)
    with pytest.raises(ImportError, match="pip install yake"):
        VietnameseKeywordExtractor()
