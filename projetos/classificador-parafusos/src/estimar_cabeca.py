"""Proxy do TM: congela a base exportada e retreina só a cabeça (GAP->Dense100->Dense4) num dataset;
avalia no teste próprio e no conjunto externo. Uso: proxy_head.py <train_dir> [epocas]"""
import os, sys, glob
os.environ["TF_USE_LEGACY_KERAS"] = "1"; os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
import numpy as np, cv2, tf_keras as k

class DW(k.layers.DepthwiseConv2D):
    def __init__(s, *a, **kw): kw.pop("groups", None); super().__init__(*a, **kw)

m = k.models.load_model("/home/claude/parafusos/modelo/keras_model.h5", compile=False, custom_objects={"DepthwiseConv2D": DW})
base = m.get_layer("sequential_1")
C = ["fenda", "phillips", "allen", "background"]

def load(d, n=None):
    """features da base (em lotes, sem estourar memória) e rótulos"""
    F, y, buf = [], [], []
    def flush():
        if buf: F.append(base.predict(np.array(buf), batch_size=64, verbose=0)); buf.clear()
    for i, c in enumerate(C):
        fs = sorted(glob.glob(f"{d}/{c}/*.jpg"))
        if n: fs = fs[::max(len(fs) // n, 1)][:n]
        for f in fs:
            im = cv2.resize(cv2.cvtColor(cv2.imread(f), cv2.COLOR_BGR2RGB), (224, 224))
            buf.append(im.astype(np.float32) / 127.5 - 1); y.append(i)
            if len(buf) >= 128: flush()
    flush()
    return np.concatenate(F), np.array(y)

Ftr, ytr = load(sys.argv[1]); Fte, yte = load("/home/claude/parafusos/dataset_tm/test")
Fex, yex = load("/home/claude/externo_pedro", n=400)
k.utils.set_random_seed(0)
head = k.Sequential([k.layers.InputLayer(input_shape=Ftr.shape[1:]),
                     k.layers.Dense(100, activation="relu"), k.layers.Dense(4, activation="softmax")])
head.compile(optimizer=k.optimizers.Adam(1e-3), loss="sparse_categorical_crossentropy")
head.fit(Ftr, ytr, epochs=int(sys.argv[2]) if len(sys.argv) > 2 else 30, batch_size=32, verbose=0)
for nome, F, y in (("teste próprio", Fte, yte), ("externo (Pedro)", Fex, yex)):
    p = head.predict(F, verbose=0).argmax(1); cm = np.zeros((4, 4), int)
    for a, b in zip(y, p): cm[a, b] += 1
    print(f"{nome}: acc={np.mean(p == y):.3f} recall/classe={np.round(cm.diagonal() / cm.sum(1), 2)}\n{cm}")
