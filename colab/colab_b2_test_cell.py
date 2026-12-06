#@title B2-B · Ayrılmış sahne-kamera çiftlerinde test
from IPython.display import Video, display

if "B2_DIR" not in globals() or not (B2_DIR / "train.json").is_file():
    raise RuntimeError("Önce B2-A eğitim hücresini tamamla.")

b2_test = run_b2("test")
if b2_test["status"] != "complete":
    raise RuntimeError("Test raporu eksik.")
video = b2_test["episodes"][0]["video"]
if video:
    display(Video(str(B2_DIR / video), embed=True, width=420))
print("B2 raporu", B2_DIR / "b2_report.json")
