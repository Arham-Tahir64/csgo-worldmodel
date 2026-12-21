"""Supervise how decoded boundaries change over short and long forecast intervals."""
from experiment_v32 import run
from experiment_v34 import initialize, make_loss


def temporal(a, t):
    # Only compare internal changes. A jump away from the last observation earns no credit.
    def interval(n):
        p, y = a[:, n:]-a[:, :-n], t[:, n:]-t[:, :-n]
        error = (p-y).square().mean(-1)
        scale = (p.square()+y.square()).mean(-1)
        # Keep near-static and low contrast clips from dominating gradients.
        return (error/(scale+(4/255)**2)).mean()

    return .2*interval(1)+.3*interval(4)


def objective(arm):
    return make_loss(arm, temporal=temporal)


if __name__ == "__main__":
    run(35, ("temporal",), initialize, None, make_loss=objective)
