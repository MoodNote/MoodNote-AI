from conftest import make_pool

from src.qa.cross_llm_audit import select_cross_llm_rows
from src.utils.config_schema import CrossLLMAuditParams

CFG = CrossLLMAuditParams(audit_fraction=0.5, seed=44, max_unnatural_rate=0.1, min_cohens_kappa=0.7)


def test_select_cross_llm_rows_is_a_seeded_fraction():
    pool = make_pool()
    selected = select_cross_llm_rows(pool, CFG)
    assert len(selected) == len(pool) // 2
    assert selected.equals(select_cross_llm_rows(pool, CFG))
    assert selected.index.isin(pool.index).all()
