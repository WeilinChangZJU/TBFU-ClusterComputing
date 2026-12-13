from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
from .raw import arr_sha, build, check, read, save, sha, signature

CATEGORIES = {
    1: "Private Self-emp-not-inc Self-emp-inc Federal-gov Local-gov State-gov Without-pay Never-worked ?",
    3: "Bachelors Some-college 11th HS-grad Prof-school Assoc-acdm Assoc-voc 9th 7th-8th 12th Masters 1st-4th 10th Doctorate 5th-6th Preschool",
    5: "Married-civ-spouse Divorced Never-married Separated Widowed Married-spouse-absent Married-AF-spouse",
    6: "Tech-support Craft-repair Other-service Sales Exec-managerial Prof-specialty Handlers-cleaners Machine-op-inspct Adm-clerical Farming-fishing Transport-moving Priv-house-serv Protective-serv Armed-Forces ?",
    7: "Wife Own-child Husband Not-in-family Other-relative Unmarried",
    8: "White Asian-Pac-Islander Amer-Indian-Eskimo Other Black",
    9: "Female Male",
    13: "United-States Cambodia England Puerto-Rico Canada Germany Outlying-US(Guam-USVI-etc) India Japan Greece South China Cuba Iran Honduras Philippines Italy Poland Jamaica Vietnam Mexico Portugal Ireland France Dominican-Republic Laos Ecuador Taiwan Haiti Columbia Hungary Guatemala Nicaragua Scotland Thailand Yugoslavia El-Salvador Trinadad&Tobago Peru Hong Holand-Netherlands ?",
}
NUMERIC = (0, 2, 4, 10, 11, 12)


def _numeric(x):
    z = x[:, NUMERIC].copy()
    z[z == b"?"] = b"nan"
    return z.astype(np.float64)


def _standard(x, axis):
    sd = x.std(axis=axis, ddof=0)
    return (x.mean(axis=axis), np.where(sd > 0, sd, 1.0))


def _adult(x, median, mu, scale):
    num = _numeric(x)
    transformed = [(np.where(np.isnan(num), median, num) - mu) / scale]
    for col, words in CATEGORIES.items():
        encoded = x[:, col, None] == np.asarray(words.split(), dtype="S")[None, :]
        check((encoded.sum(axis=1) == 1).all(), f"unknown Adult category col={col}")
        transformed.append(encoded)
    result = np.column_stack(transformed).astype(np.float32)
    check(result.shape == (len(x), 108) and np.isfinite(result).all(), "Adult encoding")
    return result


def _pca(z, k):
    mu, sd = _standard(z, 0)
    a = (z - mu) / sd
    eig, v = np.linalg.eigh(a.T @ a / len(a))
    axes = v[:, -k:][:, ::-1].copy()
    axes *= np.sign(axes[np.abs(axes).argmax(axis=0), np.arange(k)])
    check(np.allclose(axes.T @ axes, np.eye(k), rtol=0, atol=1e-10), "PCA orthogonality")
    return (mu, sd, axes, float(eig[-k:].sum() / eig.sum()))


def _prepare(out, task, src, fit, k, encoder):
    info = {
        "raw": src.name,
        "fit_hash": arr_sha(fit),
        "fit_rows": len(fit),
        "fit_role": "public_fit",
        "code": sha(Path(__file__)),
        "pca": k,
    }
    save(out, fit=fit)
    if k:
        with threadpool_limits(limits=4, user_api="blas"):
            if encoder is not None:
                src, encoder_meta = encoder
                info["encoder"] = encoder_meta
            z = read(src, "x")[fit].reshape(len(fit), -1).astype(np.float64)
            mu, sd, axes, retained = _pca(z, k)
            save(out, mean=mu, scale=sd, axes=axes)
            info.update(variance_ratio=retained, axis_hash=arr_sha(axes))
            for key in ("x", "tx"):
                raw = read(src, key)
                a = np.empty((len(raw), k), np.float32)
                for i in range(0, len(raw), 4096):
                    block = raw[i : i + 4096]
                    a[i : i + 4096] = (block.reshape(len(block), -1) - mu) / sd @ axes
                check(np.isfinite(a).all(), "PCA feature range")
                save(out, **{key: a})
    elif task == "Adult":
        x = _numeric(read(src, "x")[fit])
        median = np.nanmedian(x, axis=0)
        mu, sd = _standard(np.where(np.isnan(x), median, x), 0)
        save(out, mean=mu, scale=sd, median=median)
        for key in ("x", "tx"):
            save(out, **{key: _adult(read(src, key), median, mu, sd)})
    else:
        x = read(src, "x")[fit].astype(np.float64)
        if task.startswith("CIFAR"):
            x /= 255
        mu, sd = _standard(x, (0, 2, 3))
        save(out, mean=mu, scale=sd)
    return info


def features(src, task, fit, net, *, verify=False):
    k = {"ridge32": 32, "ridge128": 128}.get(net, 0)
    encoder = None
    if k == 128:
        check(task == "CIFAR-10", "P2 task")
        from .encoder import encoded

        encoder = encoded(src, verify=verify)
    elif k == 32:
        check(task == "FEMNIST", "H1 task")
    tag = signature([sha(Path(__file__)), src.name, arr_sha(fit), k, encoder[0].name if encoder else None])[
        :20
    ]
    return build(f"fit-{task}-{tag}", lambda p: _prepare(p, task, src, fit, k, encoder), verify)


def materialize(src, transformed, key, ids):
    if (transformed / (key + ".npy")).exists():
        return read(transformed, key)[ids]
    x = read(src, key)[ids]
    data = x.astype(np.float32, copy=False)
    if x.dtype == np.uint8:
        data /= 255
    data -= read(transformed, "mean").astype(np.float32)[None, :, None, None]
    data /= read(transformed, "scale").astype(np.float32)[None, :, None, None]
    return data
