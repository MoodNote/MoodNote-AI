import pytest

from src.utils.keyword_extractor import VietnameseKeywordExtractor

TEXT = "hôm_nay tôi đi học ở trường đại_học bách_khoa và gặp bạn_bè rất vui"


@pytest.fixture(scope="module")
def extractor():
    return VietnameseKeywordExtractor(max_keywords=5)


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
    assert "hôm nay" in extractor.extract(TEXT)
    text = "hợp_tác_xã nông_nghiệp ở quê tôi vừa nhận giải_thưởng , cả làng vui vì hợp_tác_xã làm ăn tốt"
    keywords = extractor.extract(text)
    assert "hợp tác xã" in keywords
    assert not {"hợp", "tác", "xã"} & set(keywords)


def test_dedup_limit_reaches_yake(extractor):
    assert extractor.extractor.config["dedup_lim"] == 0.5
