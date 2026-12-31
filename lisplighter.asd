(asdf:defsystem "lisplighter"
  :description "Common Lisp tensor operations, autodiff and neural-network layers"
  :version "0.1.0"
  :depends-on ("array-operations")
  :serial t
  :components ((:file "src/tensor") (:file "src/layers"))
  :in-order-to ((test-op (test-op "lisplighter/tests"))))

(asdf:defsystem "lisplighter/sparse"
  :description "Sparse affine features and incremental inference"
  :depends-on ("lisplighter")
  :components ((:file "src/sparse")))

(asdf:defsystem "lisplighter/vulkan"
  :description "Optional Vulkan FP32 backend via CFFI"
  :depends-on ("lisplighter" "cffi")
  :components ((:file "src/vulkan")))

(asdf:defsystem "lisplighter/tests"
  :depends-on ("lisplighter" "lisplighter/sparse")
  :components ((:file "tests/test"))
  :perform (test-op (o c)
             (declare (ignore o c))
             (uiop:symbol-call :lisplighter.tests :run-tests)))

(asdf:defsystem "lisplighter/onnx"
  :description "Read-only ONNX protobuf graph metadata and raw initializer tensors"
  :depends-on ("lisplighter" "babel")
  :components ((:file "src/onnx")))

(asdf:defsystem "lisplighter/onnx-tests"
  :depends-on ("lisplighter/onnx")
  :components ((:file "tests/onnx-test"))
  :perform (test-op (o c)
             (declare (ignore o c))
             (uiop:symbol-call :lisplighter.onnx-tests :run-tests)))
