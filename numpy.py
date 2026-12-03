import numpy as np

# ==============================================================================
# 1. ARRAY CREATION & DTYPES
# ==============================================================================
a1 = np.array([10, 20, 30])                         # 1-D array
a2 = np.array([[1, 2, 3], [4, 5, 6]], dtype=float)  # 2-D array (2 rows, 3 cols)

z = np.zeros((2, 3))            # 2x3 matrix of 0.0
o = np.ones((3, 2), dtype=int)  # 3x2 matrix of 1s
f = np.full((2, 2), 7)          # 2x2 matrix filled with 7
e = np.empty((2, 2))            # Uninitialized (garbage values until assigned)
I = np.eye(3)                   # 3x3 Identity matrix (1s on diagonal)

r1 = np.arange(0, 10, 2)        # [0, 2, 4, 6, 8] -> (start, stop_excl, step)
r2 = np.linspace(0, 1, 5)       # [0., 0.25, 0.5, 0.75, 1.] -> 5 evenly spaced

ints = np.array([1.2, 2.9]).astype(np.int32)  # [1, 2] -> truncates decimals

# ==============================================================================
# 2. ARRAY ATTRIBUTES (INSPECTION)
# ==============================================================================
# arr.ndim      -> Number of axes/dimensions (e.g., 2)
# arr.shape     -> Tuple of dimensions (rows, cols)
# arr.size      -> Total number of elements
# arr.dtype     -> Data type (int32, int64, float64, bool)
# arr.itemsize  -> Bytes per element
# arr.nbytes    -> Total bytes (size * itemsize)

# ==============================================================================
# 3. INDEXING, SLICING, VIEWS VS COPIES
# ==============================================================================
m = np.array([[10, 20, 30, 40],
              [50, 60, 70, 80],
              [90, 10, 11, 12]])

val = m[1, 2]           # 70 (row 1, col 2)
sub = m[0:2, 1:3]       # Rows 0..1, Cols 1..2 -> [[20, 30], [60, 70]]
col2 = m[:, 2]          # All rows, col 2 -> [30, 70, 11]
last_row = m[-1, :]     # Last row -> [90, 10, 11, 12]

# EXAM TRAP: Slicing creates a VIEW (modifies original!). Use .copy() for independence.
view = m[0:2, 0:2]      # Shares memory with m
safe_copy = m[0:2, 0:2].copy()  # Independent array

# ==============================================================================
# 4. RESHAPING, FLATTENING & TRANSPOSE
# ==============================================================================
flat = np.arange(12)
mat = flat.reshape(3, 4)     # 3x4 matrix (total elements must match: 12 == 12)
auto = flat.reshape(3, -1)   # -1 infers cols automatically -> (3, 4)

f_copy = mat.flatten()       # 1-D COPY (safe to modify)
r_view = mat.ravel()         # 1-D VIEW (modifying r_view alters mat)

transposed = mat.T           # Swaps rows & cols: (3, 4) -> (4, 3) (or np.transpose(mat))

# ==============================================================================
# 5. STACKING, CONCATENATING & SPLITTING
# ==============================================================================
A = np.array([[1, 2], [3, 4]])
B = np.array([[5, 6], [7, 8]])

v_cat = np.concatenate((A, B), axis=0)  # Stack vertically (4, 2) -> same as np.vstack((A, B))
h_cat = np.concatenate((A, B), axis=1)  # Stack horizontally (2, 4) -> same as np.hstack((A, B))
new_ax = np.stack((A, B), axis=0)       # Adds a new dimension -> (2, 2, 2)

# Splitting (must divide evenly)
parts = np.split(np.arange(12), 3)      # 3 equal 1-D arrays of length 4
left, right = np.hsplit(mat, 2)         # Split columns into 2 halves
top, mid, bot = np.vsplit(mat, 3)       # Split rows into 3 parts

# ==============================================================================
# 6. ELEMENT-WISE OPS, UFUNCS & BROADCASTING
# ==============================================================================
x = np.array([1, 4, 9, 16])
# Arithmetic: x + 2, x - 1, x * 3, x / 2, x ** 2, x % 3 (all element-wise)
# Ufuncs: np.sqrt(x), np.square(x), np.exp(x), np.log(x), np.sin(x)

# Broadcasting: smaller array stretches across compatible dimensions without copying
X_feat = np.random.default_rng(42).normal(50, 10, size=(10, 4))  # 10 samples, 4 features
col_mean = np.mean(X_feat, axis=0)   # Shape (4,)
col_std = np.std(X_feat, axis=0)     # Shape (4,)
X_standardized = (X_feat - col_mean) / col_std  # (10,4) - (4,) broadcasts row-by-row!

# ==============================================================================
# 7. AGGREGATIONS & AXIS RULE (CRITICAL FOR EXAM)
# ==============================================================================
# axis=0 -> collapses rows (operates DOWN columns -> 1 result per column/subject/feature)
# axis=1 -> collapses cols (operates ACROSS rows -> 1 result per row/student/sensor)
marks = np.array([[70, 80, 90],
                  [60, 75, 85],
                  [90, 95, 88]])

overall_avg = np.mean(marks)          # Scalar mean of all elements
subject_avg = np.mean(marks, axis=0)  # Shape (3,) -> mean per column
student_tot = np.sum(marks, axis=1)   # Shape (3,) -> total per row
top_student_idx = np.argmax(student_tot)  # Index of highest total (2)

# Other aggregations: np.median(), np.min(), np.max(), np.std(), np.var(), np.argmin(), np.prod()

# ==============================================================================
# 8. BOOLEAN FILTERING, MULTIPLE CONDITIONS & np.where()
# ==============================================================================
scores = np.array([45, 70, 32, 88, 55, 92])

passed = scores[scores >= 50]  # [70, 88, 55, 92]
count_pass = np.sum(scores >= 50)  # Counts True values -> 4

# Multiple conditions: MUST use &, |, ~ and wrap each condition in ()
mid = scores[(scores >= 50) & (scores <= 80)]  # [70, 55]

# Vectorized if-else: np.where(condition, value_if_true, value_if_false)
grades = np.where(scores >= 50, "Pass", "Fail")
binary_img = np.where(scores > 60, 255, 0)  # Thresholding pattern

# ==============================================================================
# 9. SORTING, SEARCHING & UNIQUE COUNTS
# ==============================================================================
arr = np.array([50, 10, 40, 20, 30])
sorted_vals = np.sort(arr)      # [10, 20, 30, 40, 50] (returns sorted copy)
sort_idx = np.argsort(arr)      # [1, 3, 4, 2, 0] (indices that would sort arr)
coords = np.argwhere(arr > 25)  # Indices where condition is True -> [[0], [2], [4]]

dup = np.array([1, 2, 2, 3, 3, 3])
uniq, counts = np.unique(dup, return_counts=True)  # uniq=[1,2,3], counts=[1,2,3]

# ==============================================================================
# 10. INSERT, APPEND & DELETE (RETURNS NEW ARRAY; DOES NOT MODIFY IN-PLACE)
# ==============================================================================
base = np.array([10, 20, 30])
arr_app = np.append(base, 40)        # [10, 20, 30, 40]
arr_ins = np.insert(base, 1, 99)     # [10, 99, 20, 30]
arr_del = np.delete(base, 1)         # [10, 30]

# ==============================================================================
# 11. RANDOM NUMBERS (REPRODUCIBLE GENERATOR)
# ==============================================================================
rng = np.random.default_rng(42)               # Fixed seed for reproducibility
u = rng.random(5)                             # 5 floats in [0.0, 1.0)
ri = rng.integers(0, 100, size=(3, 4))        # 3x4 ints in [0, 100)
norm = rng.normal(loc=0, scale=1, size=1000)  # 1000 samples from N(mean=0, std=1)

# ==============================================================================
# 12. HANDLING MISSING VALUES (NaN)
# ==============================================================================
data = np.array([10.0, 20.0, np.nan, 40.0])

nan_mask = np.isnan(data)          # [False, False, True, False]
nan_count = np.sum(nan_mask)       # 1
mean_clean = np.nanmean(data)      # 23.333... (ignores NaN; also np.nansum, np.nanstd)

# Impute NaNs with column/array mean (common exam task)
data[np.isnan(data)] = np.nanmean(data)
assert not np.isnan(data).any()    # Verify zero NaNs remain

# ==============================================================================
# 13. LINEAR ALGEBRA BASICS
# ==============================================================================
M1 = np.array([[1, 2], [3, 4]])
M2 = np.array([[5, 6], [7, 8]])

mat_mul = M1 @ M2                  # Matrix multiplication (preferred over np.dot for 2D)
dot_1d = np.array([1, 2]) @ np.array([3, 4])  # Vector dot product -> 11
det_M1 = np.linalg.det(M1)         # Determinant (-2.0)
if det_M1 != 0:                    # Always guard inverse against singular matrix (det == 0)
    inv_M1 = np.linalg.inv(M1)     # Matrix inverse
