;;;; Optional OpenBLAS, explicit ABI with pinned single-float buffers.
(defpackage #:lisplighter.blas
  (:use #:cl)
  (:export #:open-blas #:close-blas #:make-sgemm #:with-blas))
(in-package #:lisplighter.blas)
(defstruct blas library int-type sgemm)
(defun open-blas (path &key (abi :lp64) (symbol "cblas_sgemm"))
  (let ((lib (cffi:load-foreign-library path)))
    (handler-case
        (make-blas :library lib :int-type (ecase abi (:lp64 :int) (:ilp64 :int64))
                   :sgemm (cffi:foreign-symbol-pointer symbol :library lib))
      (error (e) (cffi:close-foreign-library lib) (error e)))))
(defun close-blas (b) (cffi:close-foreign-library (blas-library b)))
(defun make-sgemm (backend)
  (let ((fn (blas-sgemm backend)) (itype (blas-int-type backend)))
    (when (cffi:null-pointer-p fn) (error "BLAS SGEMM symbol unavailable"))
    (lambda (a ao b bo c co m k n)
      (cffi:with-pointer-to-vector-data (ap a)
        (cffi:with-pointer-to-vector-data (bp b)
          (cffi:with-pointer-to-vector-data (cp c)
            (let ((av (cffi:inc-pointer ap (* 4 ao))) (bv (cffi:inc-pointer bp (* 4 bo))) (cv (cffi:inc-pointer cp (* 4 co))))
              (ecase itype
                (:int
                 (cffi:foreign-funcall-pointer fn () :int 101 :int 111 :int 111
                   :int m :int n :int k :float 1.0f0 :pointer av :int k :pointer bv :int n
                   :float 0.0f0 :pointer cv :int n :void))
                (:int64
                 (cffi:foreign-funcall-pointer fn () :int 101 :int 111 :int 111
                   :int64 m :int64 n :int64 k :float 1.0f0 :pointer av :int64 k :pointer bv :int64 n
                   :float 0.0f0 :pointer cv :int64 n :void))))))))))
(defmacro with-blas ((var path &rest options) &body body)
  `(let ((,var (open-blas ,path ,@options)))
     (unwind-protect (let ((lisplighter.ndarray:*sgemm* (make-sgemm ,var))) ,@body)
       (close-blas ,var))))
