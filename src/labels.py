"""Plain names for the model inputs."""
NAMES = {
    "h_games": "Games played so far", "h_rate": "Win rate, all past votes", "h_bad": "Share of answers voted bad", "h_rate_7d": "Win rate, last 7 days",
    "h_rate_28d": "Win rate, last 28 days", "h_rate_lag": "Win rate, last week", "h_momentum": "Win-rate change, 7 days against 28", "h_len": "Past answer length",
    "h_fmt": "Past use of formatting", "h_bt": "Leaderboard strength", "h_bt_28d": "Leaderboard strength, last 28 days", "h_elo": "Running Elo",
    "h_age": "Days since first seen", "te_seg": "Past win rate on this prompt type", "te_len_seg": "Past answer length on this prompt type",
    "te_topic": "Past win rate on this topic", "te_head_to_head": "Past results between these two models", "pr_log_in": "Input price", "pr_log_out": "Output price",
    "ix_bt_code": "Strength × code", "ix_bt_math": "Strength × math", "ix_bt_creative": "Strength × creative", "ix_bt_english": "Strength × English",
    "ix_bt_log_chars": "Strength × prompt length", "ix_len_code": "Answer length × code", "ix_len_log_chars": "Answer length × prompt length",
    "ix_bt_price": "Strength × size of price gap", "ps_log_chars": "Prompt characters (log)", "ps_log_words": "Prompt words (log)", "ps_turns": "Turns in the chat",
    "ps_code_fence": "Code blocks in prompt", "ps_code_marks": "Code symbols in prompt", "ps_digits": "Digits in prompt", "ps_questions": "Question marks",
    "ps_lines": "Lines in prompt", "ps_math_marks": "Math symbols in prompt", "ps_upper": "Capital letters", "ps_non_latin": "Non-Latin characters",
    "ps_bullets": "List items in prompt", "ps_word_len": "Average word length", "tm_hour_sin": "Hour of day (sine)", "tm_hour_cos": "Hour of day (cosine)",
    "tm_weekday_sin": "Weekday (sine)", "tm_weekday_cos": "Weekday (cosine)", "pt_code": "Probability of code", "pt_creative": "Probability of creative writing",
    "pt_math": "Probability of math", "pt_other": "Probability of another type", "pt_english": "Probability of English", "rest": "All other inputs"}


def label(name):
    if name.startswith("pc_"):
        return f"Prompt meaning, direction {int(name[3:]) + 1}"
    if name.startswith(("id_", "org_")):
        kind, _, what = name.partition("_")
        return f"{'Model' if kind == 'id' else 'Provider'} is {what}"
    return NAMES.get(name, name)
