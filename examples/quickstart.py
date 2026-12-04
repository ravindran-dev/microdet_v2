"""python examples/quickstart.py path/to/best.pt path/to/image.jpg"""

import sys

from microdet import MicroDet

model = MicroDet(sys.argv[1])
result = model.predict(sys.argv[2], conf=0.25)[0]
print(result.to_json())
result.save("runs/predict/quickstart.jpg")
