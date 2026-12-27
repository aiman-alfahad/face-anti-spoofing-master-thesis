#python detect_blinks.py --shape-predictor shape_predictor_68_face_landmarks.dat
# import the necessary packages
from scipy.spatial import distance as dist
from imutils.video import FileVideoStream
from tensorflow.keras.preprocessing.image import load_img,img_to_array
from imutils.video import VideoStream
from keras_vggface import utils
from keras.engine import  Model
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
vgg_features = VGGFace(model='vgg16', include_top=False, input_shape=(224, 224, 3), pooling='avg')
def eye_aspect_ratio(eye):  
	# compute the euclidean distances between the two sets of
	# vertical eye landmarks (x, y)-coordinates
	A = dist.euclidean(eye[1], eye[5])
	B = dist.euclidean(eye[2], eye[4])

	# compute the euclidean distance between the horizontal
	# eye landmark (x, y)-coordinates
	C = dist.euclidean(eye[0], eye[3])

	# compute the eye aspect ratio
	ear = (A + B) / (2.0 * C)

	# return the eye aspect ratio
	return ear
    # construct the argument parse and parse the arguments
ap = argparse.ArgumentParser()
ap.add_argument("-p", "--shape-predictor", required=True,
	help="path to facial landmark predictor")
args = vars(ap.parse_args())
# define two constants, one for the eye aspect ratio to indicate
# blink and then a second constant for the number of consecutive
# frames the eye must be below the threshold
EYE_AR_THRESH = 0.3
EYE_AR_CONSEC_FRAMES = 3
# initialize the frame counters and the total number of blinks
COUNTER = 0
TOTAL = 0
# initialize dlib's face detector (HOG-based) and then create
# the facial landmark predictor
print("[INFO] loading facial landmark predictor...")
detector = dlib.get_frontal_face_detector()
predictor = dlib.shape_predictor(args["shape_predictor"])
# grab the indexes of the facial landmarks for the left and
# right eye, respectively
(lStart, lEnd) = face_utils.FACIAL_LANDMARKS_IDXS["left_eye"]
(rStart, rEnd) = face_utils.FACIAL_LANDMARKS_IDXS["right_eye"]
# start the video stream thread
print("[INFO] starting video stream thread...")
fileStream = True
vs = VideoStream(src=0).start()
fileStream = False
time.sleep(1.0)

# loop over frames from the video stream
while True:
	# if this is a file video stream, then we need to check if
	# there any more frames left in the buffer to process
	if fileStream and not vs.more():
		break

	# grab the frame from the threaded video file stream, resize
	# it, and convert it to grayscale
	# channels)
	frame = vs.read()
	frame = imutils.resize(frame, width=450)
	gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
	
	
	

	# detect faces in the grayscale frame
	rects = detector(gray, 0)
    # loop over the face detections
	for  (i,rect ) in enumerate(rects):
		# determine the facial landmarks for the face region, then
		# convert the facial landmark (x, y)-coordinates to a NumPy
		# array
		shape = predictor(gray, rect)
		shape = face_utils.shape_to_np(shape)
		
		# convert dlib's rectangle to a OpenCV-style bounding box
		# [i.e., (x, y, w, h)], then draw the face bounding box
		(x, y, w, h) = face_utils.rect_to_bb(rect)
		
		# extract the left and right eye coordinates, then use the
		# coordinates to compute the eye aspect ratio for both eyes
		leftEye = shape[lStart:lEnd]
		rightEye = shape[rStart:rEnd]
		leftEAR = eye_aspect_ratio(leftEye)
		rightEAR = eye_aspect_ratio(rightEye)

		# average the eye aspect ratio together for both eyes
		ear = (leftEAR + rightEAR) / 2.0
	
        # compute the convex hull for the left and right eye, then
		# visualize each of the eyes
		
        # check to see if the eye aspect ratio is below the blink
		# threshold, and if so, increment the blink frame counter
		if ear < EYE_AR_THRESH:
			COUNTER += 1
			
		# otherwise, the eye aspect ratio is not below the blink
		# threshold
		else:
			# if the eyes were closed for a sufficient number of
			# then increment the total number of blinks
			if COUNTER >= EYE_AR_CONSEC_FRAMES:
				TOTAL += 1
				
			

			# reset the eye frame counter
			COUNTER = 0
		if TOTAL < 3 :
		   print("photo")
		   cv2.putText(frame, "PHOTO :{}".format( i), (x - 10, y - 10),
		   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
		else :
		   face=frame[y:y+h,x:x+w]
		   face=cv2.resize(face,(224,224))
		   face=img_to_array(face)
		   face=np.expand_dims(face,axis=0)
		   face = face.astype("float") / 255.0
		   img_encode=vgg_features.predict(face)
		   image_test=(np.squeeze(K.eval(img_encode)).tolist())
		   image_test=np.array(image_test)
		   x_train = np.load('my_array.npy')
		   y_train = np.load('my_labels.npy')
		   def findCosineDistance(source_representation, test_representation):
		    a = np.matmul(np.transpose(source_representation), test_representation)
		    b = np.sum(np.multiply(source_representation, source_representation))
		    c = np.sum(np.multiply(test_representation, test_representation))
		    return 1 - (a / (np.sqrt(b) * np.sqrt(c)))
		 
		   def prediction_cosine_similarity(x_train,y_train, image_test):
		    size = np.shape(x_train)[0]
		    distance = 1
		    y_pred = 0
		    for i in range (0, size):
		     d= findCosineDistance(x_train[i], image_test)
		     if d < distance : 
		      distance = d
		      y_pred = y_train[i]
		    return y_pred, distance
		   i,d = prediction_cosine_similarity(x_train, y_train, image_test)
		   if i == 1 :
		    pred="mask"
		    print(pred)
		    cv2.putText(frame, "Mask :{}".format( i), (x - 10, y - 10),
			cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
		   else :
		    pred="real"
		    print("real")
		    cv2.putText(frame, "Real :{}".format( i), (x - 10, y - 10),
			cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
			
		cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 0, 255), 2)

		      
		   
		   
		   
			  
			  
			   
			   
			   
			  
			
	     
		   
        # draw the total number of blinks on the frame along with
		# the computed eye aspect ratio for the frame

		
		'''cv2.putText(frame, "Blinks: {}".format(TOTAL), (10, 30),
			cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
		cv2.putText(frame, "EAR: {:.2f}".format(ear), (300, 30),
			cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
		#cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 0, 255), 2)'''
		
	   
 
	# show the frame
	
	cv2.imshow("Frame", frame)
	key = cv2.waitKey(1) & 0xFF
 
	# if the `q` key was pressed, break from the loop
	if key == ord("q"):
		break

# do a bit of cleanup
cv2.destroyAllWindows()
vs.stop()