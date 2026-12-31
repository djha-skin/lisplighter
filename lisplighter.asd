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

(asdf:defsystem "lisplighter/graph"
  :description "Contiguous typed N-D tensor reference inference for ONNX graphs"
  :depends-on ("lisplighter/onnx")
  :components ((:file "src/ndarray") (:file "src/graph")))

(asdf:defsystem "lisplighter/blas"
  :description "Optional CBLAS FP32 matrix backend; explicit LP64 or ILP64 ABI"
  :depends-on ("lisplighter/graph" "cffi")
  :components ((:file "src/blas")))

(asdf:defsystem "lisplighter/graph-vulkan"
  :description "Vulkan FP32 backend for contiguous graph matrices"
  :depends-on ("lisplighter/graph" "lisplighter/vulkan")
  :components ((:file "src/graph-vulkan")))

(asdf:defsystem "lisplighter/graph-tests"
  :depends-on ("lisplighter/graph")
  :components ((:file "tests/graph-test"))
  :perform (test-op (o c)
             (declare (ignore o c))
             (uiop:symbol-call :lisplighter.graph-tests :run-tests)))

(asdf:defsystem "lisplighter/graph-qpu"
  :description "Optional VideoCore VI direct-QPU FP32 GEMM with explicit shape fallback"
  :depends-on ("lisplighter/graph-vulkan")
  :components ((:file "src/graph-qpu")))

(asdf:defsystem "lisplighter/resident-vulkan"
  :description "Device-resident FP32 Vulkan compute arena"
  :depends-on ("lisplighter/graph" "cffi")
  :components ((:file "src/resident-vulkan")))
