import pandas as pd

df = pd.read_csv(r"data\Student_Mental_Health_Wearable.csv")

# check if missing values
print("\nMissing values per column:")
print(df.isna().sum().to_string())
print(f"Total missing cells: {df.isna().sum().sum()}\n({100 * df.isna().sum().sum() / df.size:.2f}% of all cells)")

# check how many rows per student
print("===========================\nRows per student:")
print(df.groupby("Student_ID").size().describe())

# check if label is constant per student
print("===========================\nLabel counts:")
print(df["Mental_Health_Label"].value_counts().to_string())

labels_per_student = df.groupby("Student_ID")["Mental_Health_Label"].nunique()
print("\nDistinct labels per student:")
print((labels_per_student.value_counts() / 300.0).to_string())