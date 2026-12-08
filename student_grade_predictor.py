"""Student grade estimator using a small educational KNN regression dataset."""
import tkinter as tk
from tkinter import messagebox
import math

# Synthetic example data: (study hours/week, attendance %, previous score, final score).
# These records are illustrative only, not real student data.
TRAINING_DATA = [
    ((1, 55, 45), 48), ((2, 60, 50), 53), ((2, 70, 55), 58),
    ((3, 65, 58), 59), ((3, 75, 62), 64), ((4, 70, 60), 63),
    ((4, 80, 68), 70), ((5, 78, 70), 72), ((5, 85, 74), 77),
    ((6, 82, 72), 76), ((6, 90, 80), 84), ((7, 88, 83), 87),
    ((7, 95, 86), 91), ((8, 96, 90), 95), ((1, 40, 35), 39),
    ((2, 50, 42), 47), ((3, 55, 48), 52), ((5, 70, 64), 67),
    ((6, 75, 68), 72), ((8, 85, 82), 87),
]
FEATURE_RANGES = (8.0, 100.0, 100.0)


def predict_grade(study_hours, attendance, previous_score, k=3):
    """Predict a score by averaging targets of the k nearest normalized examples."""
    query = (study_hours, attendance, previous_score)
    distances = []
    for features, final_score in TRAINING_DATA:
        distance = math.sqrt(sum(((value - example) / scale) ** 2
                                 for value, example, scale in zip(query, features, FEATURE_RANGES)))
        distances.append((distance, final_score))
    nearest = sorted(distances, key=lambda item: item[0])[:k]
    estimate = sum(score for _, score in nearest) / len(nearest)
    return max(0, min(100, round(estimate))), nearest


class GradePredictorApp:
    def __init__(self, root):
        self.root = root
        root.title("نظام توقع درجات الطلاب")
        root.geometry("600x590")
        root.minsize(520, 500)
        root.configure(bg="#f3f6fb")

        tk.Label(root, text="نظام توقع درجات الطلاب", font=("Arial", 22, "bold"),
                 bg="#f3f6fb", fg="#183153").pack(pady=(22, 5))
        tk.Label(root, text="أدخل بيانات الطالب للحصول على تقدير تعليمي للدرجة النهائية",
                 font=("Arial", 11), bg="#f3f6fb", fg="#53657d").pack(pady=(0, 18))

        form = tk.Frame(root, bg="white", padx=22, pady=14, highlightbackground="#d7dfeb", highlightthickness=1)
        form.pack(fill="x", padx=40)
        self.entries = {}
        fields = [
            ("ساعات الدراسة أسبوعياً (0–8)", "hours", "5"),
            ("نسبة الحضور (0–100)", "attendance", "85"),
            ("الدرجة السابقة (0–100)", "previous", "75"),
        ]
        for label, key, default in fields:
            tk.Label(form, text=label, font=("Arial", 11, "bold"), bg="white", fg="#183153").pack(anchor="e", pady=(6, 3))
            entry = tk.Entry(form, font=("Arial", 12), justify="center", relief="solid", bd=1)
            entry.insert(0, default)
            entry.pack(fill="x", ipady=5)
            self.entries[key] = entry

        tk.Button(root, text="توقّع الدرجة", command=self.run_prediction, font=("Arial", 12, "bold"),
                  bg="#2563eb", fg="white", relief="flat", padx=22, pady=9).pack(pady=16)

        result = tk.Frame(root, bg="white", padx=15, pady=12, highlightbackground="#d7dfeb", highlightthickness=1)
        result.pack(fill="both", expand=True, padx=40, pady=(0, 15))
        self.grade_label = tk.Label(result, text="النتيجة ستظهر هنا", font=("Arial", 20, "bold"),
                                    bg="white", fg="#183153")
        self.grade_label.pack(pady=(8, 6))
        self.details = tk.Label(result, text="", font=("Arial", 11), bg="white", fg="#53657d", wraplength=440)
        self.details.pack(pady=5)
        tk.Label(root, text="تنبيه: نموذج تعليمي ببيانات تجريبية، وليس أداة رسمية لاتخاذ قرارات دراسية.",
                 font=("Arial", 9), bg="#f3f6fb", fg="#64748b").pack(pady=(0, 10))

    def run_prediction(self):
        try:
            hours = float(self.entries["hours"].get())
            attendance = float(self.entries["attendance"].get())
            previous = float(self.entries["previous"].get())
            if not (0 <= hours <= 8 and 0 <= attendance <= 100 and 0 <= previous <= 100):
                raise ValueError
        except ValueError:
            messagebox.showerror("بيانات غير صحيحة", "أدخل أرقاماً ضمن النطاقات الموضحة بجانب الحقول.")
            return

        grade, nearest = predict_grade(hours, attendance, previous)
        if grade >= 90:
            level, color = "ممتاز", "#15803d"
        elif grade >= 80:
            level, color = "جيد جداً", "#16a34a"
        elif grade >= 70:
            level, color = "جيد", "#2563eb"
        elif grade >= 60:
            level, color = "مقبول", "#d97706"
        else:
            level, color = "يحتاج إلى دعم", "#dc2626"
        self.grade_label.configure(text=f"الدرجة التقديرية: {grade} / 100", fg=color)
        neighbor_scores = ", ".join(str(score) for _, score in nearest)
        self.details.configure(text=f"التقدير: {level}\nأقرب 3 درجات من بيانات التدريب: {neighbor_scores}\n"
                                    "تُحسب النتيجة بمتوسط درجات الحالات الأقرب للمدخل.")


if __name__ == "__main__":
    main_window = tk.Tk()
    GradePredictorApp(main_window)
    main_window.mainloop()
