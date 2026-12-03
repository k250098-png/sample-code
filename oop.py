from abc import ABC, abstractmethod

# ==============================================================================
# 1. PILLARS OF OOP (EXAM CONCEPTUAL SUMMARY)
# ==============================================================================
# 1. Encapsulation -> Bundling data + methods in a class & restricting direct access (__private)
# 2. Inheritance   -> Child class acquires attributes & methods from a Parent class
# 3. Polymorphism  -> "Many forms": same method name behaves differently across classes (overriding)
# 4. Abstraction   -> Hiding implementation details; enforcing blueprints via ABC & @abstractmethod

# ==============================================================================
# 2. CLASSES, OBJECTS, CONSTRUCTOR (__init__) & CLASS VS INSTANCE VARIABLES
# ==============================================================================
class Student:
    # Class Variable: shared across ALL instances of the class
    university = "FAST-NUCES"

    # Constructor: runs automatically when an object is instantiated
    def __init__(self, name, roll_no):
        # Instance Variables: unique to each object (defined with self)
        self.name = name
        self.roll_no = roll_no

    def display_info(self):
        print(f"Name: {self.name} | Roll: {self.roll_no} | Uni: {Student.university}")

s1 = Student("Ali", "24K-0001")
s2 = Student("Sara", "24K-0002")
# s1.university == s2.university == "FAST-NUCES"

# ==============================================================================
# 3. ACCESS MODIFIERS: PUBLIC, PROTECTED (_) & PRIVATE (__)
# ==============================================================================
class Account:
    def __init__(self, username, status, password):
        self.username = username       # Public: accessible inside & outside class
        self._status = status          # Protected (_): convention for class & subclasses
        self.__password = password     # Private (__): name-mangled (_Account__password)

    def show_secret(self):
        return self.__password         # Accessible inside the class methods

acc = Account("ali_dev", "Active", "secret123")
print(acc.username)                    # Works (Public)
print(acc._status)                     # Works by convention, though meant for internal/subclass use
# print(acc.__password)                # EXAM TRAP: Raises AttributeError! Must use a getter/method.

# ==============================================================================
# 4. ENCAPSULATION: GETTERS, SETTERS & CONSTRAINT VALIDATION
# ==============================================================================
class PasswordVault:
    def __init__(self, username, password):
        self.username = username
        self._vault_status = "Locked"
        self.__password = password     # Protected from direct external modification

    # Getter
    def get_status(self):
        return self._vault_status

    # Setter with validation
    def change_password(self, old_pw, new_pw):
        if old_pw == self.__password and len(new_pw) >= 6:
            self.__password = new_pw
            print("Password updated.")
        else:
            print("Update failed: invalid old password or weak new password.")

    def verify_password(self, entered_pw):
        if entered_pw == self.__password:
            self._vault_status = "Unlocked"
            print("Access Granted")
            return True
        print("Access Denied")
        return False

# ==============================================================================
# 5. MULTI-CONDITION CHECKS IN METHODS (COMMON LAB EXAM TRAP)
# ==============================================================================
class Computer:
    def __init__(self, cpu, ram, battery):
        self.cpu = cpu
        self.ram = ram
        self.battery = battery

    def system_status(self):
        # EXAM TRAP: Use separate 'if' statements (NOT 'elif') when multiple warnings can apply!
        warnings = []
        if self.cpu > 80:
            warnings.append("Heavy CPU Load")
        if self.ram > 85:
            warnings.append("High Memory Usage")
        if self.battery < 20:
            warnings.append("Low Battery")

        if warnings:
            for w in warnings:
                print(w)
        else:
            print("System Operating Normally")

# ==============================================================================
# 6. INHERITANCE: SINGLE, HIERARCHICAL, HYBRID & super()
# ==============================================================================
# --- A. Single & Hierarchical Inheritance + super().__init__() ---
class Robot:
    def __init__(self, name, battery):
        self.name = name
        self.battery = battery

    def charge(self, amount=20):
        self.battery = min(100, self.battery + amount)

    def move(self):
        print(f"{self.name} is moving.")

class DeliveryRobot(Robot):
    def __init__(self, name, battery, destination):
        super().__init__(name, battery)   # Calls Parent (Robot) constructor
        self.destination = destination

    def move(self):                       # Method Overriding with state constraint
        if self.battery < 20:
            print(f"{self.name}: Low battery ({self.battery}%). Cannot move.")
        else:
            self.battery -= 10
            print(f"{self.name} moving to delivery location: {self.destination}")

class SecurityRobot(Robot):
    def move(self):
        if self.battery < 20:
            print(f"{self.name}: Low battery. Cannot patrol.")
        else:
            self.battery -= 10
            print(f"{self.name} patrolling assigned sector.")

# --- B. Hybrid Inheritance (Hierarchical + Multiple Inheritance) ---
class Person:
    def person_info(self):
        print("Person")

class StudentRole(Person):
    def student_info(self):
        print("Student")

class TeacherRole(Person):
    def teacher_info(self):
        print("Teacher")

class TeachingAssistant(StudentRole, TeacherRole):  # Inherits from both StudentRole & TeacherRole
    def assistant_info(self):
        print("Teaching Assistant")

ta = TeachingAssistant()
ta.person_info()
ta.student_info()
ta.teacher_info()
ta.assistant_info()

# ==============================================================================
# 7. POLYMORPHISM VIA METHOD OVERRIDING
# ==============================================================================
class SecuritySystem:
    def respond(self):
        print("Generic security response")

class Firewall(SecuritySystem):
    def respond(self):
        print("Block suspicious network traffic")

class Antivirus(SecuritySystem):
    def respond(self):
        print("Isolate malicious files")

class IntrusionDetectionSystem(SecuritySystem):
    def respond(self):
        print("Generate security alert")

# Polymorphic loop: same interface (.respond()) produces different behavior per object
tools = [Firewall(), Antivirus(), IntrusionDetectionSystem()]
for tool in tools:
    tool.respond()

# ==============================================================================
# 8. ABSTRACTION (ABC & @abstractmethod)
# ==============================================================================
class Shape(ABC):
    @abstractmethod
    def area(self):
        pass                       # Subclasses MUST implement this method

class Circle(Shape):
    def __init__(self, radius):
        self.radius = radius

    def area(self):
        return 3.14159 * (self.radius ** 2)

class Rectangle(Shape):
    def __init__(self, length, width):
        self.length = length
        self.width = width

    def area(self):
        return self.length * self.width

# s = Shape()                      # EXAM TRAP: Raises TypeError (cannot instantiate abstract class!)
c = Circle(5)
r = Rectangle(10, 4)
print("Circle Area:", c.area(), "| Rectangle Area:", r.area())
