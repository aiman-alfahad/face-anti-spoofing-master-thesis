
# python detect_blinks.py --shape-predictor shape_predictor_68_face_landmarks.dat

# import the necessary packages
from scipy.spatial import distance as dist
from tensorflow.keras.preprocessing.image import img_to_array
from keras_vggface import utils
from keras import Model
from keras.layers import Flatten, Dense, Input
from keras_vggface.vggface import VGGFace
import tensorflow.keras.backend as K
from imutils import face_utils
import numpy as np
import argparse
import imutils
import time
import dlib
import cv2


# Load VGGFace model
vgg_features = VGGFace(
    model='vgg16',
    include_top=False,
    input_shape=(224, 224, 3),
    pooling='avg'
)


def eye_aspect_ratio(eye):
    A = dist.euclidean(eye[1], eye[5])
    B = dist.euclidean(eye[2], eye[4])
    C = dist.euclidean(eye[0], eye[3])

    ear = (A + B) / (2.0 * C)
    return ear


# construct the argument parse and parse the arguments
ap = argparse.ArgumentParser()
ap.add_argument(
    "-p",
    "--shape-predictor",
    required=True,
    help="path to facial landmark predictor"
)
args = vars(ap.parse_args())


# define constants
EYE_AR_THRESH = 0.3
EYE_AR_CONSEC_FRAMES = 3

# initialize frame counters and total number of blinks
COUNTER = 0
TOTAL = 0


# initialize dlib's face detector and landmark predictor
print("[INFO] loading facial landmark predictor...")

detector = dlib.get_frontal_face_detector()
predictor = dlib.shape_predictor(args["shape_predictor"])


# grab indexes of facial landmarks for the left and right eyes
(lStart, lEnd) = face_utils.FACIAL_LANDMARKS_IDXS["left_eye"]
(rStart, rEnd) = face_utils.FACIAL_LANDMARKS_IDXS["right_eye"]


# start camera using DirectShow
print("[INFO] starting video stream...")

vs = cv2.VideoCapture(0, cv2.CAP_DSHOW)

if not vs.isOpened():
    print("[ERROR] Cannot open camera!")
    vs.release()
    raise SystemExit

vs.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
vs.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

time.sleep(1.0)

print("[INFO] Camera started successfully!")


# loop over frames from the video stream
while True:

    # grab frame from camera
    ret, frame = vs.read()

    # check if camera returned a valid frame
    if not ret or frame is None:
        print("[ERROR] Camera frame not received!")
        break

    # resize frame and convert it to grayscale
    frame = imutils.resize(frame, width=450)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # detect faces in grayscale frame
    rects = detector(gray, 0)

    # loop over face detections
    for (i, rect) in enumerate(rects):

        # determine facial landmarks
        shape = predictor(gray, rect)
        shape = face_utils.shape_to_np(shape)

        # convert rectangle to bounding box
        (x, y, w, h) = face_utils.rect_to_bb(rect)

        # extract left and right eye coordinates
        leftEye = shape[lStart:lEnd]
        rightEye = shape[rStart:rEnd]

        # calculate EAR for both eyes
        leftEAR = eye_aspect_ratio(leftEye)
        rightEAR = eye_aspect_ratio(rightEye)

        # average eye aspect ratio
        ear = (leftEAR + rightEAR) / 2.0

        # check if eye aspect ratio is below blink threshold
        if ear < EYE_AR_THRESH:
            COUNTER += 1

        else:
            if COUNTER >= EYE_AR_CONSEC_FRAMES:
                TOTAL += 1

            COUNTER = 0

        # Display blink count
        cv2.putText(
            frame,
            "Blinks: {}".format(TOTAL),
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 0, 255),
            2
        )

        # Anti-spoofing condition
        if TOTAL < 3:

            print("photo")

            cv2.putText(
                frame,
                "PHOTO",
                (x - 10, y - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 255, 0),
                2
            )

            cv2.rectangle(
                frame,
                (x, y),
                (x + w, y + h),
                (0, 0, 255),
                2
            )

            # Do not execute face classification
            continue

        # Face classification starts only after 3 blinks
        face = frame[y:y+h, x:x+w]

        if face.size == 0:
            continue

        face = cv2.resize(face, (224, 224))
        face = img_to_array(face)
        face = np.expand_dims(face, axis=0)
        face = face.astype("float") / 255.0

        img_encode = vgg_features.predict(face, verbose=0)

        image_test = np.squeeze(K.eval(img_encode)).tolist()
        image_test = np.array(image_test)

        x_train = np.load('my_array.npy')
        y_train = np.load('my_labels.npy')

        def findCosineDistance(
            source_representation,
            test_representation
        ):
            a = np.matmul(
                np.transpose(source_representation),
                test_representation
            )

            b = np.sum(
                np.multiply(
                    source_representation,
                    source_representation
                )
            )

            c = np.sum(
                np.multiply(
                    test_representation,
                    test_representation
                )
            )

            return 1 - (a / (np.sqrt(b) * np.sqrt(c)))

        def prediction_cosine_similarity(
            x_train,
            y_train,
            image_test
        ):
            size = np.shape(x_train)[0]
            distance = 1
            y_pred = 0

            for j in range(0, size):
                d = findCosineDistance(
                    x_train[j],
                    image_test
                )

                if d < distance:
                    distance = d
                    y_pred = y_train[j]

            return y_pred, distance

        i, d = prediction_cosine_similarity(
            x_train,
            y_train,
            image_test
        )

        if i == 1:
            pred = "mask"
            print(pred)

            cv2.putText(
                frame,
                "Mask :{}".format(i),
                (x - 10, y - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 255, 0),
                2
            )

        else:
            pred = "real"
            print("real")

            cv2.putText(
                frame,
                "Real :{}".format(i),
                (x - 10, y - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 255, 0),
                2
            )

        # Draw face rectangle
        cv2.rectangle(
            frame,
            (x, y),
            (x + w, y + h),
            (0, 0, 255),
            2
        )

    # show the frame
    cv2.imshow("Frame", frame)

    key = cv2.waitKey(1) & 0xFF

    # press q to quit
    if key == ord("q"):
        break


# cleanup
vs.release()
cv2.destroyAllWindows()
