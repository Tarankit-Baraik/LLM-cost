from src.data import leaderboard as lb


def test_names_match_across_spellings():
    assert "claude-opus-5-5" in lb.spellings("Claude Opus 5.5 (High)")
    assert "claude-sonnet-5-5" in lb.spellings("claude-sonnet-5.5-xhigh")
    assert "deepseek-v4-pro" in lb.spellings("deepseek-v4-pro-high-20260813")
    assert lb.spellings("GPT-4o mini")[0] == "gpt-4o-mini"  # a different model must keep its own name


def test_price_prefers_the_maker_then_the_median():
    index = {"glm-5": [("zai/glm-5", 1.4, 4.4), ("wandb/GLM-5", 0.7, 3.0)], "open-1": [("a/open-1", 1, 2), ("b/open-1", 3, 6)]}
    assert lb.price(index, "GLM-5 (Max)", "zai")[2:] == (1.4, 4.4)
    assert lb.price(index, "Open 1", "someone")[2:] == (2, 4)
    assert lb.price(index, "GLM-5.1", "zai") is None


def test_reasoning_flag():
    assert lb.is_reasoning("GPT-6.3 Astra (Max)") and not lb.is_reasoning("mimo-v2-flash (non-thinking)")
