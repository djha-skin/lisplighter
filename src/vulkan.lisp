;;;; Opt-in synchronous GPU matrix multiplication. Loading this system does not
;;;; load a shared library or change the CPU tensor engine.
(defpackage #:lisplighter.vulkan
  (:use #:cl)
  (:export #:vulkan-error #:open-device #:close-device #:with-device
           #:device-name #:matmul #:matmul-f32 #:matmul-or-cpu #:matmul-tensor
           #:*marshal-mode* #:*marshal-profile* #:make-marshal-profile #:marshal-profile-cpu-us
           #:marshal-profile-wall-us #:marshal-profile-counts))
(in-package #:lisplighter.vulkan)

(defstruct (device (:constructor %device (handle)))
  handle
  #+sb-thread (scratch-lock (sb-thread:make-mutex :name "Vulkan host scratch"))
  scratch-cache)
(defvar *marshal-mode* #+sbcl :bulk #-sbcl :foreign)
(defvar *marshal-profile* nil)
(defvar *marshal-pass* 0)
(defstruct marshal-profile
  (cpu-us (make-array '(2 3) :initial-element 0))
  (wall-us (make-array '(2 3) :initial-element 0))
  (counts (make-array '(2 3) :initial-element 0)))
(defun cpu-us ()
  (round (* (get-internal-run-time) 1000000) internal-time-units-per-second))
(defun wall-us ()
  #+sbcl (multiple-value-bind (sec us) (sb-ext:get-time-of-day) (+ (* sec 1000000) us))
  #-sbcl (round (* (get-internal-real-time) 1000000) internal-time-units-per-second))
(defmacro profile-phase ((phase) &body body)
  (let ((p (gensym)) (cpu (gensym)) (wall (gensym)))
    `(let ((,p *marshal-profile*))
       (if ,p
           (let ((,cpu (cpu-us)) (,wall (wall-us)))
             (multiple-value-prog1 (progn ,@body)
               (incf (aref (marshal-profile-cpu-us ,p) *marshal-pass* ,phase) (- (cpu-us) ,cpu))
               (incf (aref (marshal-profile-wall-us ,p) *marshal-pass* ,phase) (- (wall-us) ,wall))
               (incf (aref (marshal-profile-counts ,p) *marshal-pass* ,phase))))
           (progn ,@body)))))

(define-condition vulkan-error (error)
  ((message :initarg :message :reader vulkan-error-message))
  (:report (lambda (condition stream)
             (format stream "LispLighter Vulkan: ~A" (vulkan-error-message condition)))))

(cffi:defcfun ("ll_vk_create" %create) :int (out :pointer))
(cffi:defcfun ("ll_vk_destroy" %destroy) :void (handle :pointer))
(cffi:defcfun ("ll_vk_name" %name) :int (handle :pointer) (out :pointer) (cap :size))
(cffi:defcfun ("ll_vk_last_error" %last-error) :size (out :pointer) (cap :size))
(cffi:defcfun ("ll_vk_matmul" %matmul) :int
  (handle :pointer) (a :pointer) (a-length :size) (b :pointer) (b-length :size)
  (out :pointer) (out-length :size) (rows :uint32) (inner :uint32) (cols :uint32))
(cffi:defcfun ("ll_vk_matmul_prepared" %matmul-prepared) :int
  (handle :pointer) (a :pointer) (a-length :size) (b :pointer) (b-length :size)
  (out :pointer) (out-length :size) (rows :uint32) (inner :uint32) (cols :uint32)
  (tiled :uint32))
(defun dispatch-matmul (kernel handle fa fb fc m k n)
  (check-status
   (ecase kernel
     (:scalar (%matmul handle fa (* m k) fb (* k n) fc (* m n) m k n))
     (:prepared (%matmul-prepared handle fa (* m k) fb (* k n) fc (* m n) m k n 0))
     (:tiled (%matmul-prepared handle fa (* m k) fb (* k n) fc (* m n) m k n 1)))))


(defun check-status (status)
  (unless (zerop status)
    (let ((size (1+ (%last-error (cffi:null-pointer) 0))))
      (cffi:with-foreign-object (buffer :uint8 size)
        (%last-error buffer size)
        (error 'vulkan-error :message (cffi:foreign-string-to-lisp buffer))))))

(defun default-library ()
  (asdf:system-relative-pathname
    "lisplighter" "vulkan-backend/target/release/liblisplighter_vulkan.so"))

(defun open-device (&optional (library (default-library)))
  "Create a hardware Vulkan compute context, or signal VULKAN-ERROR."
  (handler-case (cffi:load-foreign-library library)
    (cffi:load-foreign-library-error (err)
      (error 'vulkan-error :message (princ-to-string err))))
  (cffi:with-foreign-object (p :pointer)
    (check-status (%create p))
    (%device (cffi:mem-ref p :pointer))))

(defun close-device (device)
  "Release DEVICE. Calling again is harmless. Do not close during an operation."
  (check-type device device)
  (let ((handle (device-handle device)))
    (unless (cffi:null-pointer-p handle)
      (%destroy handle)
      (setf (device-handle device) (cffi:null-pointer))))
  (setf (device-scratch-cache device) nil)
  nil)

(defmacro with-device ((var &optional library) &body body)
  "Open a device and close it even on a nonlocal exit."
  `(let ((,var (open-device ,@(when library (list library)))))
     (unwind-protect (progn ,@body)
       (close-device ,var))))

(defun open-handle (device)
  (check-type device device)
  (let ((handle (device-handle device)))
    (when (cffi:null-pointer-p handle)
      (error 'vulkan-error :message "device is closed"))
    handle))

(defun device-name (device)
  (cffi:with-foreign-object (buffer :uint8 256)
    (check-status (%name (open-handle device) buffer 256))
    (cffi:foreign-string-to-lisp buffer)))

(defun matmul-foreign (device a b &key (kernel :scalar))
  "Multiply compatible double-float matrices on DEVICE in FP32.
Copies inputs to foreign buffers and returns a fresh double-float matrix.
Unlike LISPLIGHTER:MATMUL, this array-level primitive does not record gradients."
  (check-type a (simple-array double-float (* *)))
  (check-type b (simple-array double-float (* *)))
  (destructuring-bind (m k) (array-dimensions a)
    (destructuring-bind (kb n) (array-dimensions b)
      (assert (= k kb) () "Incompatible matrix dimensions ~S and ~S."
              (array-dimensions a) (array-dimensions b))
      (let ((handle (open-handle device)))
        (when (or (zerop m) (zerop k) (zerop n))
          (return-from matmul-foreign (lisplighter:matrix m n)))
        (unless (every (lambda (x) (typep x '(unsigned-byte 32))) (list m k n))
          (error 'vulkan-error :message "matrix dimensions exceed Vulkan ABI limits"))
        (cffi:with-foreign-objects ((fa :float (* m k)) (fb :float (* k n))
                                    (fc :float (* m n)))
          (profile-phase (0)
            (dotimes (i (* m k))
              (setf (cffi:mem-aref fa :float i) (coerce (row-major-aref a i) 'single-float)))
            (dotimes (i (* k n))
              (setf (cffi:mem-aref fb :float i) (coerce (row-major-aref b i) 'single-float))))
          (profile-phase (1) (dispatch-matmul kernel handle fa fb fc m k n))
          (profile-phase (2)
            (let ((out (lisplighter:matrix m n)))
              (dotimes (i (* m n) out)
                (setf (row-major-aref out i) (coerce (cffi:mem-aref fc :float i) 'double-float))))))))))

#+sbcl
(defun double-to-single! (a out)
  (declare (type (simple-array double-float (* *)) a)
           (type (simple-array single-float (* *)) out)
           (optimize (speed 3) (safety 1)))
  (assert (= (array-total-size a) (array-total-size out)))
  (dotimes (i (array-total-size a) out)
    (setf (row-major-aref out i) (coerce (row-major-aref a i) 'single-float))))
#+sbcl
(defun single-to-double (a)
  (declare (type (simple-array single-float (* *)) a)
           (optimize (speed 3) (safety 1)))
  (let ((out (lisplighter:matrix (array-dimension a 0) (array-dimension a 1))))
    (declare (type (simple-array double-float (* *)) out))
    (dotimes (i (array-total-size a) out)
      (setf (row-major-aref out i) (coerce (row-major-aref a i) 'double-float)))))
#+sbcl
(defun make-host-scratch (m k n)
  (list (make-array (list m k) :element-type 'single-float)
        (make-array (list k n) :element-type 'single-float)
        (make-array (list m n) :element-type 'single-float)))
#+sbcl
(defun get-host-scratch (device m k n)
  ;; Device lock held by caller; only host FP32 scratch is cached, not outputs
  ;; or tensors. At most three exact shapes and 64 MiB matrix payload.
  (let* ((key (list m k n)) (cache (device-scratch-cache device))
         (old (assoc key cache :test #'equal))
         (bytes (* 4 (+ (* m k) (* k n) (* m n))))
         (entry (or old (list key bytes (make-host-scratch m k n)))))
    (unless (> bytes (* 64 1024 1024))
      (setf cache (cons entry (remove entry cache :test #'eq)))
      (loop while (or (> (length cache) 3)
                      (> (reduce #'+ cache :key #'second) (* 64 1024 1024)))
            do (setf cache (butlast cache)))
      (setf (device-scratch-cache device) cache))
    (third entry)))
#+sbcl
(defun pinned-dispatch (kernel handle a b out m k n)
  ;; CFFI pins the specialized storage vectors for the entire synchronous ABI call.
  ;; The Rust implementation copies and waits before returning; no pointers
  ;; escape the dynamic pin scope, including when a failure is signaled.
  (cffi:with-pointer-to-vector-data (fa (sb-ext:array-storage-vector a))
    (cffi:with-pointer-to-vector-data (fb (sb-ext:array-storage-vector b))
      (cffi:with-pointer-to-vector-data (fc (sb-ext:array-storage-vector out))
        (dispatch-matmul kernel handle fa fb fc m k n)))))
#+sbcl
(defun matmul-bulk (device a b kernel reuse)
  (check-type a (simple-array double-float (* *)))
  (check-type b (simple-array double-float (* *)))
  (destructuring-bind (m k) (array-dimensions a)
    (destructuring-bind (kb n) (array-dimensions b)
      (assert (= k kb))
      (let ((handle (open-handle device)))
        (when (or (zerop m) (zerop k) (zerop n))
          (return-from matmul-bulk (lisplighter:matrix m n)))
        (unless (every (lambda (x) (typep x '(unsigned-byte 32))) (list m k n))
          (error 'vulkan-error :message "matrix dimensions exceed Vulkan ABI limits"))
        (flet ((run ()
                 (destructuring-bind (fa fb fc)
                     (profile-phase (0)
                       (let ((s (if reuse (get-host-scratch device m k n)
                                    (make-host-scratch m k n))))
                         (double-to-single! a (first s))
                         (double-to-single! b (second s))
                         s))
                   (profile-phase (1) (pinned-dispatch kernel handle fa fb fc m k n))
                   (profile-phase (2) (single-to-double fc)))))
          #+sb-thread (if reuse (sb-thread:with-mutex ((device-scratch-lock device)) (run)) (run))
          #-sb-thread (run))))))
(defun matmul (device a b &key (kernel :scalar))
  "FP32 Vulkan product on explicit device, fresh FP64 result. SBCL uses
  typed bulk conversion + synchronized pinning by default; :FOREIGN is the
  portable old path, :REUSE also caches bounded host FP32 scratch arrays."
  (ecase *marshal-mode*
    (:foreign (matmul-foreign device a b :kernel kernel))
    (:bulk #+sbcl (matmul-bulk device a b kernel nil)
           #-sbcl (matmul-foreign device a b :kernel kernel))
    (:reuse #+sbcl (matmul-bulk device a b kernel t)
            #-sbcl (matmul-foreign device a b :kernel kernel))))

(defun matmul-or-cpu (device a b &key (kernel :scalar))
  "Use DEVICE, or NIL for CPU. On device failure use CPU and return the condition as a third value.
The second value is :VULKAN or :CPU. Shape/type errors are not hidden."
  (labels ((cpu ()
             (let ((lisplighter:*record-gradients* nil))
               (lisplighter:tensor-data
                 (lisplighter:matmul (lisplighter:leaf a) (lisplighter:leaf b))))))
    (if device
        (handler-case (values (matmul device a b :kernel kernel) :vulkan)
          (vulkan-error (err) (values (cpu) :cpu err)))
        (values (cpu) :cpu))))

(defun matmul-f32 (device a b &key (kernel :tiled))
  "Explicit single-float arrays for host FP32 pipelines. On SBCL pin their
storage vectors for the synchronous C ABI; other Lisps can use the copying
compatibility MATMUL path. Output is always a fresh FP32 matrix."
  (check-type a (simple-array single-float (* *)))
  (check-type b (simple-array single-float (* *)))
  (destructuring-bind (m k) (array-dimensions a)
    (destructuring-bind (kb n) (array-dimensions b)
      (assert (= k kb))
      (unless (every (lambda (x) (typep x '(unsigned-byte 32))) (list m k n))
        (error 'vulkan-error :message "matrix dimensions exceed Vulkan ABI limits"))
      (let ((out (make-array (list m n) :element-type 'single-float :initial-element 0.0f0))
            (handle (open-handle device)))
        (unless (or (zerop m) (zerop k) (zerop n))
          #+sbcl
          (pinned-dispatch kernel handle a b out m k n)
          #-sbcl
          (cffi:with-foreign-objects ((fa :float (* m k)) (fb :float (* k n)) (fc :float (* m n)))
            (dotimes (i (* m k)) (setf (cffi:mem-aref fa :float i) (row-major-aref a i)))
            (dotimes (i (* k n)) (setf (cffi:mem-aref fb :float i) (row-major-aref b i)))
            (dispatch-matmul kernel handle fa fb fc m k n)
            (dotimes (i (* m n)) (setf (row-major-aref out i) (cffi:mem-aref fc :float i)))))
        out))))

(defun matmul-tensor (device a b &key (kernel :tiled) (fallback t))
  "Opt-in GPU-aware rank-two tensor multiplication and pullback.
FP32 products are widened to the CPU tape's double-float storage. Each failed
device dispatch falls back to CPU. Does not change LISPLIGHTER:MATMUL."
  (flet ((mm (x y) (if fallback (matmul-or-cpu device x y :kernel kernel) (matmul device x y :kernel kernel))))
    (lisplighter::node
     (mm (lisplighter:tensor-data a) (lisplighter:tensor-data b))
     (list a b)
     (lambda (g)
       (let ((*marshal-pass* 1))
         (lisplighter::accumulate! a (mm g (lisplighter::transpose-array (lisplighter:tensor-data b))))
         (lisplighter::accumulate! b (mm (lisplighter::transpose-array (lisplighter:tensor-data a)) g)))))))
