def validate_then_fit(trainer, fit):
    from replay_validation import run
    return run(trainer, fit)
