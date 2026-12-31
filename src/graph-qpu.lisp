;;;; Optional Raspberry Pi 4 VideoCore VI synchronous GEMM.
;;;; Shape fallback is explicitly supplied by the caller; errors are fatal.
(defpackage #:lisplighter.graph-qpu
  (:use #:cl)
  (:export #:open-device #:close-device #:make-sgemm #:supported-shape-p #:profile))
(in-package #:lisplighter.graph-qpu)
(defstruct qpu-device library handle (calls 0) (fallback-calls 0) (seconds 0d0) (fallback-seconds 0d0))
(cffi:defcfun ("ll_qpu_create" %create) :int (kernel-path :pointer) (out :pointer))
(cffi:defcfun ("ll_qpu_destroy" %destroy) :void (handle :pointer))
(cffi:defcfun ("ll_qpu_last_error" %last-error) :string)
(cffi:defcfun ("ll_qpu_sgemm" %sgemm) :int
  (handle :pointer) (a :pointer) (a-length :size) (b :pointer) (b-length :size)
  (out :pointer) (out-length :size) (m :uint32) (k :uint32) (n :uint32))
(defun open-device (library &optional kernel)
  (let ((lib (cffi:load-foreign-library library)))
    (handler-case
        (cffi:with-foreign-object (p :pointer)
          (setf (cffi:mem-ref p :pointer) (cffi:null-pointer))
          (let ((rc (if kernel
                        (cffi:with-foreign-string (name (namestring (truename kernel))) (%create name p))
                        (%create (cffi:null-pointer) p))))
            (unless (zerop rc) (error "VideoCore VI: ~A" (%last-error))))
          (make-qpu-device :library lib :handle (cffi:mem-ref p :pointer)))
      (error (e) (cffi:close-foreign-library lib) (error e)))))
(defun close-device (d)
  (unless (cffi:null-pointer-p (qpu-device-handle d))
    (%destroy (qpu-device-handle d))
    (setf (qpu-device-handle d) (cffi:null-pointer))
    (cffi:close-foreign-library (qpu-device-library d))))
(defun supported-shape-p (m k n)
  (and (<= 1 m 4096) (<= 1 k 4096) (<= 64 n 4096)
       (or (and (>= m 32) (zerop (mod m 32)) (zerop (mod n 64)))
           (and (<= m 16) (zerop (mod n 128)) (>= (* k n) 262144)))
       ;; conservative alignment/headroom inside 16 MiB GPU allocation,
       ;; with the padded row tile included.
       (<= (* 4 (+ (* (max m 16) k) (* k n) (* (max m 16) n))) (- (* 16 1024 1024) 65536))))
(defun profile (d &optional (stream *standard-output*))
  (format stream "QPU_PROFILE qpu_calls=~D qpu_seconds=~,6F fallback_calls=~D fallback_seconds=~,6F~%"
          (qpu-device-calls d) (qpu-device-seconds d)
          (qpu-device-fallback-calls d) (qpu-device-fallback-seconds d)))
(defun make-sgemm (d fallback)
  "Return a synchronous single-device backend. Direct QPU for validated tile
shapes; the caller supplies another backend for smaller or ragged matrices."
  (lambda (a ao b bo c co m k n)
    (unless (and (<= (+ ao (* m k)) (length a)) (<= (+ bo (* k n)) (length b))
                 (<= (+ co (* m n)) (length c)))
      (error "QPU matrix slice out of range"))
    (let ((t0 (get-internal-real-time)))
      (if (supported-shape-p m k n)
          (progn
            (cffi:with-pointer-to-vector-data (ap a)
              (cffi:with-pointer-to-vector-data (bp b)
                (cffi:with-pointer-to-vector-data (cp c)
                  (unless (zerop (%sgemm (qpu-device-handle d) (cffi:inc-pointer ap (* 4 ao)) (* m k)
                                        (cffi:inc-pointer bp (* 4 bo)) (* k n)
                                        (cffi:inc-pointer cp (* 4 co)) (* m n) m k n))
                    (error "QPU SGEMM: ~A" (%last-error))))))
            (incf (qpu-device-calls d))
            (incf (qpu-device-seconds d) (/ (- (get-internal-real-time) t0) internal-time-units-per-second 1d0)))
          (progn (funcall fallback a ao b bo c co m k n)
                 (incf (qpu-device-fallback-calls d))
                 (incf (qpu-device-fallback-seconds d) (/ (- (get-internal-real-time) t0) internal-time-units-per-second 1d0)))))))
