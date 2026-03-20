
try:
    import cv2
    print("cv2: OK")
except ImportError as e:
    print(f"cv2: FAILED - {e}")

try:
    import mediapipe as mp
    if hasattr(mp, 'solutions'):
        print("mediapipe: OK (solutions found)")
    else:
        print(f"mediapipe: FAILED - 'solutions' attribute missing. Dir: {dir(mp)}")
except ImportError as e:
    print(f"mediapipe: FAILED - {e}")

try:
    import tensorflow as tf
    print(f"tensorflow: OK (Version {tf.__version__})")
except ImportError as e:
    print(f"tensorflow: FAILED - {e}")

try:
    import numpy
    print("numpy: OK")
except ImportError as e:
    print(f"numpy: FAILED - {e}")
