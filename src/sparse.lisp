;;;; Generic binary sparse affine layer, independent of chess.
(in-package #:lisplighter)

(export '(sparse-affine make-sparse-state sparse-state-shift sparse-state-data
          sparse-feature-delta sparse-state-features sparse-state-refresh))

(defun canonical-feature-set (features rows)
  ;; A sorted SET, not a multiset; reject malformed IDs/duplicates explicitly.
  (let ((ids (sort (copy-list (coerce features 'list)) #'<)))
    (loop for rest on ids for f = (car rest)
          do (assert (and (typep f 'fixnum) (<= 0 f) (< f rows)))
             (assert (not (eql f (cadr rest)))))
    ids))

(defun sparse-row-shift! (out w ids sign)
  (declare (type mat out w) (type double-float sign) (optimize (speed 3) (safety 1)))
  (let ((width (array-dimension w 1)))
    (dolist (f ids)
      (declare (type fixnum f))
      (dotimes (j width)
        (incf (aref out 0 j) (* sign (aref w f j)))))))

(defun sparse-array (w bias ids)
  (check-type w mat)
  (check-type bias mat)
  (assert (equal (array-dimensions bias) (list 1 (array-dimension w 1))))
  (let ((out (matrix 1 (array-dimension w 1))))
    (dotimes (j (array-dimension w 1)) (setf (aref out 0 j) (aref bias 0 j)))
    (sparse-row-shift! out w ids 1d0)
    out))

(defun sparse-affine (weights bias features)
  "Autodiff b+sum(W_i) for a binary feature set. W=(features x hidden), b=(1 x hidden)."
  (let* ((w (tensor-data weights))
         (ids (canonical-feature-set features (array-dimension w 0)))
         (out (sparse-array w (tensor-data bias) ids)))
    (node out (list weights bias)
          (lambda (g)
            ;; Unlike gather-rows, we don't allocate an active-features x width
            ;; matrix in the forward path. The existing autodiff tape uses dense
            ;; gradients; zero rows stay zero.
            (let ((dx (zeros-like w)))
              (dolist (i ids)
                (dotimes (j (array-dimension w 1))
                  (setf (aref dx i j) (aref g 0 j))))
              (accumulate! weights dx)
              (accumulate! bias g))))))

(defstruct (sparse-state (:constructor %make-sparse-state))
  ;; W and bias are borrowed immutable parameters for the life of the state.
  weights bias %features data)

(defun sparse-state-features (state)
  "Return a fresh feature list. State data is read-only by convention."
  (copy-list (sparse-state-%features state)))

(defun make-sparse-state (weights bias features)
  "Construct a fresh inference state borrowing the supplied parameter arrays.
  Invalidate all states after updating either parameter array."
  (let ((ids (canonical-feature-set features (array-dimension weights 0))))
    (%make-sparse-state :weights weights :bias bias :%features ids
                       :data (sparse-array weights bias ids))))

(defun sparse-state-refresh (state)
  "Full rebuild (also removes floating-point drift)."
  (make-sparse-state (sparse-state-weights state) (sparse-state-bias state)
                     (sparse-state-%features state)))

(defun sparse-feature-delta (old new)
  "Return (values additions removals). OLD/NEW are canonical sorted feature lists."
  (let (add remove)
    (loop while (and old new) do
      (cond ((= (car old) (car new)) (pop old) (pop new))
            ((< (car old) (car new)) (push (pop old) remove))
            (t (push (pop new) add))))
    (values (nconc (nreverse add) (copy-list new))
            (nconc (nreverse remove) (copy-list old)))))

(defun merge-sparse-delta (old additions removals)
  ;; All three lists are sorted. One pass validates set semantics and
  ;; constructs a fresh list without mutating the parent or caller.
  (let ((result nil))
    (dolist (f old)
      (loop while (and additions (< (car additions) f))
            do (push (pop additions) result))
      (assert (not (and additions (= (car additions) f))))
      (assert (not (and removals (< (car removals) f))))
      (if (and removals (= (car removals) f))
          (pop removals)
          (push f result)))
    (assert (null removals))
    (nconc (nreverse result) (copy-list additions))))

(defun sparse-state-shift (state additions removals)
  "Immutable child from feature deltas; keep parent to undo in O(1).
  Validates membership before updating. Does not recompute unchanged weight rows."
  (let* ((w (sparse-state-weights state))
         (old (sparse-state-%features state))
         (rows (array-dimension w 0))
         (a (canonical-feature-set additions rows))
         (r (canonical-feature-set removals rows)))
    (let ((new (merge-sparse-delta old a r))
          (out (matrix 1 (array-dimension w 1))))
      (dotimes (j (array-dimension w 1))
        (setf (aref out 0 j) (aref (sparse-state-data state) 0 j)))
      (sparse-row-shift! out w r -1d0)
      (sparse-row-shift! out w a 1d0)
      (%make-sparse-state :weights w :bias (sparse-state-bias state) :%features new :data out))))
