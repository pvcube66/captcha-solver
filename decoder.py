"""CTC decoding shared by the server, the evaluator and training."""

import numpy as np
import torch

from train_ctc import IDX_TO_CHAR

CODE_LENGTH = 6


def decode_prediction(logits, beam_width=25, top_k=10):
    """CTC prefix beam search over softmaxed logits.

    logits: [T, B, C] model output for a single image (B=1).
    Returns (text, confidence, length_ok). Prefers the best hypothesis with
    exactly 6 characters because every CAPTCHA in this set is 6 characters;
    confidence is the per-frame geometric mean probability of the chosen
    sequence, which is comparable across images.
    """
    logp = torch.log_softmax(logits[:, 0, :], dim=1).numpy()  # [T, C]
    beams = {(): (0.0, -np.inf)}  # prefix -> (log p ending blank, log p ending char)

    for t in range(logp.shape[0]):
        row = logp[t]
        top = np.argsort(row)[-top_k:]
        nxt = {}

        def get(prefix):
            return nxt.get(prefix, (-np.inf, -np.inf))

        for prefix, (p_blank, p_char) in beams.items():
            total = np.logaddexp(p_blank, p_char)
            p_b, p_c = get(prefix)
            nxt[prefix] = (np.logaddexp(p_b, total + row[0]), p_c)
            for cls in top:
                if cls == 0:
                    continue
                ch = IDX_TO_CHAR[int(cls)]
                if prefix and prefix[-1] == ch:
                    # repeat needs a blank in between; without one it collapses
                    p_b, p_c = get(prefix)
                    nxt[prefix] = (p_b, np.logaddexp(p_c, p_char + row[cls]))
                    longer = prefix + (ch,)
                    p_b, p_c = get(longer)
                    nxt[longer] = (p_b, np.logaddexp(p_c, p_blank + row[cls]))
                else:
                    longer = prefix + (ch,)
                    p_b, p_c = get(longer)
                    nxt[longer] = (p_b, np.logaddexp(p_c, total + row[cls]))

        beams = dict(
            sorted(nxt.items(), key=lambda kv: -np.logaddexp(kv[1][0], kv[1][1]))[:beam_width]
        )

    ranked = sorted(
        ((np.logaddexp(pb, pc), prefix) for prefix, (pb, pc) in beams.items()),
        reverse=True,
    )
    six = [prefix for _, prefix in ranked if len(prefix) == CODE_LENGTH]
    best = six[0] if six else ranked[0][1]
    score = next(score for score, prefix in ranked if prefix == best)
    confidence = float(np.exp(score / logp.shape[0]))
    return "".join(best), min(confidence, 1.0), bool(six)
