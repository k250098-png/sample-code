"""
================================================================================
PROGRAMMING FOR AI — LABS 1 TO 5 MASTER REFERENCE SHEET (NO APIS)
================================================================================
How to use this sheet:
- Search by task (e.g., "frequency", "CSV", "polymorphism", "sorting").
- Redundant functions are omitted in favor of the most general/exam-ready ones
  (e.g., `csv.DictReader/DictWriter` over basic `csv.reader`, `list.pop()` over
  `del`, `.discard()` over `.remove()` when key safety matters).
- All examples are runnable as-is without blocking on `input()`.
================================================================================
"""

import os
import csv
import json
from abc import ABC, abstractmethod


# ==============================================================================
# 1. STRINGS, CONDITIONALS, LOOPS & BUILT-IN HELPERS (LABS 1 & 3)
# ==============================================================================

# --- Slicing (works identically on str, list, and tuple) ---
text = "  Machine Learning 101  "
clean = text.strip()                 # Removes leading/trailing whitespace & '\n'
first_word = clean[:7]               # 'Machine' (start inclusive, stop exclusive)
reversed_str = clean[::-1]           # '101 gninraeL enihcaM' (step -1 reverses)

# --- Essential String Methods ---
s = "Data Science with Python"
lower_s = s.lower()                  # Case normalization (also .upper(), .title())
words = s.split(" ")                 # String -> List: ['Data', 'Science', 'with', 'Python']
joined = "-".join(words)             # List -> String: 'Data-Science-with-Python'
replaced = s.replace("Python", "AI") # Replace substrings
pos = s.find("Science")              # Returns starting index (or -1 if not found)
cnt = s.count("a")                   # Counts non-overlapping occurrences
checks = (
    s.startswith("Data"),            # True
    s.endswith("Python"),            # True
    "123".isdigit(),                 # True (also .isalpha(), .isalnum(), .isspace())
)

# --- Conditionals: if-elif-else & match-case (Python 3.10+) ---
score = 78
if score >= 80:
    grade = "A"
elif score >= 50:
    grade = "Pass"
else:
    grade = "Fail"

command = 2
match command:
    case 1:
        action = "Create"
    case 2 | 3:                      # '|' matches multiple values
        action = "Read/Update"
    case _:                          # '_' is the default fallback
        action = "Invalid"

# --- Loops: range, enumerate, zip, break/continue, for-else ---
# range(start, stop, step) -> stops BEFORE `stop`
evens = [i for i in range(0, 11, 2)]         # [0, 2, 4, 6, 8, 10]
countdown = list(range(5, 0, -1))            # [5, 4, 3, 2, 1]

names = ["Ali", "Sara", "Ahmed"]
marks = [85, 92, 78]

# Use zip() to pair lists + enumerate() to get index without a manual counter
for idx, (name, mark) in enumerate(zip(names, marks), start=1):
    if mark < 80:
        continue                             # Skip to next iteration
    # print(f"{idx}. {name}: {mark}")

# for-else: `else` runs ONLY if loop completes WITHOUT hitting `break`
target = "Sara"
for n in names:
    if n == target:
        break
else:
    print("Target not found")


# ==============================================================================
# 2. FUNCTIONS, *ARGS, **KWARGS & LAMBDA (LAB 3)
# ==============================================================================

counter = 0

def process_scores(*scores, bonus=0, **meta):
    """
    *scores : collects extra positional args into a TUPLE
    bonus   : default parameter (used if caller omits it)
    **meta  : collects extra keyword args into a DICTIONARY
    """
    global counter                           # Required ONLY to reassign outer variable
    counter += 1

    adjusted = [s + bonus for s in scores]
    avg = sum(adjusted) / len(adjusted) if adjusted else 0
    return avg, max(adjusted), meta.get("subject", "General")  # Multiple return -> tuple

avg_val, top_val, subj = process_scores(70, 80, 90, bonus=5, subject="AI")

# Lambda: single-expression anonymous function (primarily used as `key` in sorting)
records = [("Ali", 85), ("Sara", 92), ("Ahmed", 78)]
# Sort descending by marks (index 1)
ranked = sorted(records, key=lambda item: item[1], reverse=True)


# ==============================================================================
# 3. CORE DATA STRUCTURES & EXAM ALGORITHMS (LABS 2 & 3)
# ==============================================================================

# --- LIST: Ordered, Mutable, Allows Duplicates | Indexing O(1), Search O(n) ---
nums = [40, 10, 30, 20]
nums.append(50)                      # Add at end -> O(1)
nums.insert(1, 15)                   # Insert at index 1 -> O(n)
nums.extend([60, 70])                # Append multiple items
removed_val = nums.pop(0)            # Remove & return item at index (default: last)
nums.sort()                          # In-place ascending sort (use sorted() for new list)

# --- TUPLE: Ordered, Immutable (Read-Only) | Prevents accidental modification ---
config = ("VoltCore", "v1.0", 12.4)
brand, version, voltage = config     # Tuple unpacking
# config[0] = "Other"                # Raises TypeError!

# --- DICTIONARY: Key-Value Pairs | Lookup, Insert, Delete all O(1) ---
student = {"name": "Ali", "marks": 85}
email = student.get("email", "N/A")  # Safe lookup (never raises KeyError)
student.update({"marks": 90, "dept": "AI"})
removed_dept = student.pop("dept")   # Delete key and return its value

# Dict comprehension
squares_map = {x: x ** 2 for x in range(1, 6)}

# --- SET: Unordered, Unique Elements | Membership (`in`) is O(1) vs List O(n) ---
course_a = {"S1", "S2", "S3"}
course_b = {"S3", "S4", "S5"}
course_a.add("S6")
course_a.discard("S99")              # Safe remove (no error if missing)

both = course_a & course_b           # Intersection: {'S3'}
either = course_a | course_b         # Union: all unique students
only_a = course_a - course_b         # Difference: in A but not B
sym_diff = course_a ^ course_b       # Symmetric difference: in A or B, not both

# --- HIGH-YIELD LAB 2/3 EXAM PATTERNS ---

# Pattern A: Frequency Counting + Most Frequent + Top-K (Labs 2 & 3)
def analyze_frequencies(items, k=2):
    freq = {}
    for item in items:
        freq[item] = freq.get(item, 0) + 1

    most_common = max(freq, key=freq.get)                 # Key with highest count
    # Rank keys by frequency descending and take top k
    top_k = sorted(freq.keys(), key=lambda x: freq[x], reverse=True)[:k]
    return freq, most_common, top_k

# Pattern B: Fast Duplicate Detection using Set (Lab 2 & 3)
def find_duplicates(items):
    seen = set()
    dups = set()
    for x in items:
        if x in seen:                                     # O(1) check
            dups.add(x)
        seen.add(x)
    return len(dups) > 0, dups

# Pattern C: Single-Pass Stock Max Profit (Lab 3 Task 5)
def max_profit(prices):
    min_price = float("inf")
    best_profit = 0
    for p in prices:
        if p < min_price:
            min_price = p
        elif p - min_price > best_profit:
            best_profit = p - min_price
    return best_profit


# ==============================================================================
# 4. OBJECT-ORIENTED PROGRAMMING (LAB 4)
# ==============================================================================

class Agent(ABC):
    """Abstract Parent Class demonstrating Abstraction & Encapsulation."""
    platform = "FAST-AI-Core"            # Class variable (shared by all instances)

    def __init__(self, name, threat_score):
        self.name = name                 # Public attribute
        self._status = "Idle"            # Protected attribute (convention)
        self.__threat_score = 0          # Private attribute (name-mangled)
        self.set_threat_score(threat_score)

    # Getter & Setter for controlled access to private attribute
    def get_threat_score(self):
        return self.__threat_score

    def set_threat_score(self, score):
        if 0 <= score <= 100:
            self.__threat_score = score
        else:
            raise ValueError("Threat score must be between 0 and 100.")

    @abstractmethod
    def respond(self):
        """Every subclass MUST override this method."""
        pass


class FirewallAgent(Agent):
    """Child Class demonstrating Inheritance & Polymorphism."""
    def __init__(self, name, threat_score, blocked_ip):
        super().__init__(name, threat_score)   # Call parent constructor
        self.blocked_ip = blocked_ip

    def respond(self):                         # Method overriding (Polymorphism)
        self._status = "Active"
        return f"[{self.name}] Blocking IP {self.blocked_ip} (Score: {self.get_threat_score()})"


class MalwareAgent(Agent):
    def respond(self):
        self._status = "Active"
        return f"[{self.name}] Quarantining infected file (Score: {self.get_threat_score()})"


# Polymorphism in action: same method call `.respond()`, different behavior
agents = [FirewallAgent("FW-1", 85, "192.168.1.50"), MalwareAgent("AV-1", 60)]
responses = [agent.respond() for agent in agents]


# ==============================================================================
# 5. EXCEPTION HANDLING & LOCAL FILE I/O: TXT, CSV, JSON (LAB 5)
# ==============================================================================

# --- A. TXT File CRUD (Read -> Modify in Memory -> Rewrite) ---
txt_path = "ref_experiments.txt"
with open(txt_path, "w", encoding="utf-8") as f:
    f.write("EXP01,ResNet,CIFAR10,0.001,20\n")
    f.write("EXP02,BERT,IMDB,0.0005,5\n")

# Update/Delete a line in TXT: read lines, transform list, write back in 'w' mode
with open(txt_path, "r", encoding="utf-8") as f:
    lines = f.read().splitlines()

updated_lines = [
    line.replace("0.001", "0.0001") + "\n"
    for line in lines
    if not line.startswith("EXP02")        # Example: delete EXP02, update EXP01
]
with open(txt_path, "w", encoding="utf-8") as f:
    f.writelines(updated_lines)


# --- B. CSV File Handling (DictReader & DictWriter) ---
# Note: Always pass newline="" on Windows to prevent blank rows.
# (If you only have lists without headers, use csv.reader() and csv.writer().)
csv_path = "ref_patients.csv"
fieldnames = ["id", "glucose", "diabetes"]
rows_to_write = [
    {"id": "P1", "glucose": 145, "diabetes": 1},
    {"id": "P2", "glucose": 98,  "diabetes": 0},
]

with open(csv_path, "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(rows_to_write)

with open(csv_path, "r", newline="", encoding="utf-8") as f:
    reader = csv.DictReader(f)
    # Note: CSV reads all values as strings -> cast to int/float for math!
    records_csv = [
        {"id": r["id"], "glucose": int(r["glucose"]), "diabetes": int(r["diabetes"])}
        for r in reader
    ]

avg_glucose = sum(r["glucose"] for r in records_csv) / len(records_csv)


# --- C. JSON File Handling + Full Exception Block ---
# Remember: json.load/dump = FILE | json.loads/dumps = STRING
json_path = "ref_models.json"
models_data = [
    {"model": "KNN", "accuracy": 0.88, "f1": 0.87},
    {"model": "RandomForest", "accuracy": 0.95, "f1": 0.94},
]

try:
    # Write JSON
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(models_data, f, indent=4)

    # Read, update, and re-save JSON
    with open(json_path, "r", encoding="utf-8") as f:
        loaded_models = json.load(f)

    best_model = max(loaded_models, key=lambda m: m["f1"])
    loaded_models.append({"model": "MLP", "accuracy": 0.93, "f1": 0.92})

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(loaded_models, f, indent=4)

except FileNotFoundError:
    print("Error: Target file does not exist.")
except json.JSONDecodeError:
    print("Error: File contains malformed JSON.")
except (ValueError, KeyError) as err:
    print(f"Data error: {err}")
else:
    print("All file operations succeeded. Best model:", best_model["model"])
finally:
    # Cleanup temporary demo files created by this reference script
    for temp_file in (txt_path, csv_path, json_path):
        if os.path.isfile(temp_file):
            os.remove(temp_file)
