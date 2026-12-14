"""Recover the binary EM statistic without changing the training reward."""
import math


def answer_em_from_reward(reward, calls, cost_lambda):
    score = reward + cost_lambda * calls
    if calls < 0 or not math.isfinite(score) or min(abs(score), abs(score - 1)) > 1e-5:
        raise ValueError("Expected binary Answer EM before search cost")
    return int(round(score))
