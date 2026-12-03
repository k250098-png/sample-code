import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd

# ==============================================================================
# 1. CHART SELECTION CHEATSHEET (EXAM CONCEPTUAL & TASK ROUTING)
# ==============================================================================
# Line Plot      -> Trends & changes over time (e.g., monthly sales, temperature)
# Bar Chart      -> Compare values across discrete categories (e.g., departments)
# Scatter Plot   -> Relationship / clusters / outliers between 2 numeric variables
# Histogram      -> Frequency distribution of a single numeric variable (bins)
# Box Plot       -> Median, Q1/Q3 quartiles, IQR spread & outliers across categories
# Heatmap        -> Matrix values, especially Pearson correlation (-1 to +1)
# Regression Plot-> Scatter + linear trend line + confidence interval (sns.regplot)

# ==============================================================================
# 2. MATPLOTLIB CORE WORKFLOW & CUSTOMIZATION TEMPLATE
# ==============================================================================
# Every Matplotlib chart follows this exact sequence:
# 1. plt.figure(figsize=(9, 5))          -> Set canvas size (width, height in inches)
# 2. plt.plot / bar / scatter / hist     -> Draw chart (pass label="..." for legend)
# 3. plt.title("...")                    -> Add chart title
# 4. plt.xlabel("...") / plt.ylabel("...") -> Label axes
# 5. plt.legend()                        -> Show legend (only works if label= was set)
# 6. plt.grid(True, linestyle="--", alpha=0.4) -> Add background gridlines
# 7. plt.tight_layout()                  -> Prevent label clipping
# 8. plt.show()                          -> Render final plot

# ==============================================================================
# 3. MATPLOTLIB PLOTS (LOW-LEVEL CONTROL)
# ==============================================================================
# --- A. Line Plot (Single & Multiple Lines) ---
months = ["Jan", "Feb", "Mar", "Apr", "May", "Jun"]
temp = [18, 20, 24, 28, 32, 35]

plt.figure(figsize=(8, 4))
plt.plot(months, temp, color="red", marker="o", linestyle="-",
         linewidth=2, markersize=7, label="Temperature")
plt.title("Monthly Temperature Variation")
plt.xlabel("Month")
plt.ylabel("Temperature (°C)")
plt.legend()
plt.grid(True, linestyle="--", alpha=0.5)
plt.tight_layout()
plt.show()

# EXAM PATTERN: Plotting multiple lines on one axis from a grouped DataFrame
# for company, group in df_filtered.groupby("company"):
#     plt.plot(group["month"], group["revenue"], marker="o", label=company)
# plt.legend()

# --- B. Vertical & Horizontal Bar Charts ---
products = ["Laptop", "Mobile", "Tablet", "Monitor"]
sales = [45, 80, 35, 50]

plt.figure(figsize=(8, 4))
plt.bar(products, sales, color="steelblue", edgecolor="black", width=0.6)
# For horizontal bars: plt.barh(products, sales, color="orange")
plt.title("Product Sales Comparison")
plt.xlabel("Products")
plt.ylabel("Units Sold")
plt.grid(axis="y", linestyle="--", alpha=0.4)
plt.tight_layout()
plt.show()

# --- C. Scatter Plot ---
hours = [1, 2, 3, 4, 5, 6, 7, 8]
marks = [42, 48, 55, 60, 68, 72, 85, 90]

plt.figure(figsize=(8, 4))
plt.scatter(hours, marks, color="green", marker="o", s=100, edgecolor="black", alpha=0.8)
plt.title("Study Hours vs Exam Marks")
plt.xlabel("Study Hours")
plt.ylabel("Exam Marks")
plt.grid(True, linestyle="--", alpha=0.4)
plt.tight_layout()
plt.show()

# --- D. Histogram ---
plt.figure(figsize=(8, 4))
plt.hist(marks, bins=5, color="teal", edgecolor="black")
plt.title("Marks Distribution")
plt.xlabel("Marks")
plt.ylabel("Frequency")
plt.tight_layout()
plt.show()

# ==============================================================================
# 4. SEABORN STATISTICAL PLOTS (DATAFRAME-FIRST: data=df, x="...", y="...")
# ==============================================================================
# Theme setup (call once at top of script/notebook):
# Options: "whitegrid", "darkgrid", "white", "dark", "ticks"
sns.set_theme(style="whitegrid")

df = pd.DataFrame({
    "Study_Hours": [1.5, 2.0, 3.0, 4.0, 5.0, 6.5, 7.5, 8.0, 9.0],
    "Exam_Score":  [45,  50,  55,  65,  78,  85,  88,  92,  96],
    "Prep_Course": ["None", "None", "None", "None", "Completed", "Completed", "Completed", "Completed", "Completed"],
    "Level":       ["Entry", "Entry", "Mid", "Mid", "Mid", "Senior", "Senior", "Senior", "Senior"]
})

# --- A. Seaborn Line Plot ---
# sns.lineplot(data=df, x="Month", y="Sales", marker="o", color="blue")

# --- B. Seaborn Bar Plot ---
# EXAM TRAP: sns.barplot computes the MEAN per category by default & draws error bars.
# Use errorbar=None to remove confidence interval lines.
# sns.barplot(data=df, x="Department", y="Employees", color="cornflowerblue", errorbar=None)

# --- C. Seaborn Scatter Plot (with hue & style grouping) ---
plt.figure(figsize=(8, 4))
sns.scatterplot(
    data=df,
    x="Study_Hours",
    y="Exam_Score",
    hue="Prep_Course",    # Colors points by category
    style="Prep_Course",  # Changes marker shape by category
    s=100
)
plt.title("Study Hours vs. Exam Score by Prep Course Status")
plt.xlabel("Study Hours")
plt.ylabel("Exam Score")
plt.grid(True)
plt.tight_layout()
plt.show()

# --- D. Seaborn Histogram + KDE Curve ---
plt.figure(figsize=(8, 4))
sns.histplot(
    data=df,
    x="Exam_Score",
    bins=5,
    hue="Prep_Course",    # Splits distribution by category
    kde=True,             # Adds smooth Kernel Density Estimate curve
    edgecolor="black"
)
plt.title("Score Distribution by Prep Course")
plt.xlabel("Exam Score")
plt.ylabel("Count")
plt.tight_layout()
plt.show()

# --- E. Seaborn Box Plot (with explicit x-axis ordering & palette) ---
plt.figure(figsize=(8, 4))
sns.boxplot(
    data=df,
    x="Level",
    y="Exam_Score",
    order=["Entry", "Mid", "Senior"],  # Enforces custom category order on x-axis
    palette="Set2"                     # Built-in color palettes: "Set2", "viridis", "coolwarm"
)
plt.title("Score Spread Across Experience Levels")
plt.xlabel("Experience Level")
plt.ylabel("Exam Score")
plt.tight_layout()
plt.show()

# --- F. Seaborn Regression Plot (Scatter + Linear Fit) ---
plt.figure(figsize=(8, 4))
sns.regplot(
    data=df,
    x="Study_Hours",
    y="Exam_Score",
    color="darkgreen",
    marker="+"
)
plt.title("Regression: Study Hours vs Exam Score")
plt.xlabel("Study Hours")
plt.ylabel("Exam Score")
plt.grid(True)
plt.tight_layout()
plt.show()

# --- G. Correlation Heatmap (HIGH EXAM PRIORITY) ---
# Pearson correlation ranges from -1 (perfect negative) to +1 (perfect positive); 0 = no linear relation
corr_matrix = df[["Study_Hours", "Exam_Score"]].corr()

plt.figure(figsize=(6, 4))
sns.heatmap(
    corr_matrix,
    annot=True,        # Prints numerical correlation values inside cells
    cmap="coolwarm",   # Color map (-1 blue, 0 white, +1 red)
    vmin=-1,           # Fixes color scale minimum at -1
    vmax=1,            # Fixes color scale maximum at +1
    fmt=".2f"          # Rounds annotations to 2 decimal places
)
plt.title("Correlation Heatmap")
plt.tight_layout()
plt.show()
