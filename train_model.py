import pandas as pd
from sklearn.linear_model import LinearRegression
import joblib
import os

# Create the dataset if the CSV doesn't exist yet
csv_path = 'jobs_automatability.csv'

if not os.path.exists(csv_path):
    data = {
        'job': [
            'Data Entry Clerk', 'Electrician', 'Registered Nurse', 'Software Developer',
            'Graphic Designer', 'Plumber', 'Customer Service Representative', 'Therapist',
            'Accountant', 'Truck Driver', 'Radiologist', 'Lawyer',
            'Elementary School Teacher', 'Cashier', 'Auto Mechanic', 'Chef',
            'Architect', 'Pharmacist', 'Police Officer', 'Journalist',
            'Translator', 'Financial Analyst', 'Construction Laborer', 'Dentist',
            'Librarian', 'Paralegal', 'Bartender', 'Airline Pilot',
            'Waiter/Waitress', 'Surgeon', 'Market Research Analyst', 'Welder',
            'Actuary', 'Carpenter', 'HR Specialist', 'Taxi Driver',
            'Veterinarian', 'Copywriter', 'Social Worker', 'Bank Teller',
            'Civil Engineer', 'Retail Salesperson', 'Clinical Psychologist', 'Data Scientist',
            'Firefighter', 'Administrative Assistant', 'Musician', 'Insurance Underwriter',
            'Farmer', 'Physical Therapist'
        ],
        'physical_skill': [
            1, 8, 5, 1, 1, 9, 2, 2, 1, 6,
            2, 1, 3, 2, 8, 6, 2, 2, 7, 2,
            1, 1, 9, 6, 2, 1, 5, 4, 5, 7,
            1, 8, 1, 8, 2, 6, 5, 1, 3, 2,
            3, 3, 2, 1, 8, 2, 3, 1, 7, 5
        ],
        'social_skill': [
            2, 3, 9, 3, 4, 3, 8, 9, 3, 2,
            4, 7, 8, 5, 3, 4, 5, 6, 7, 6,
            3, 4, 3, 7, 5, 4, 8, 5, 7, 5,
            5, 2, 3, 3, 8, 5, 7, 4, 9, 6,
            4, 7, 9, 3, 6, 6, 5, 3, 3, 8
        ],
        'creativity': [
            1, 4, 4, 7, 9, 3, 2, 6, 3, 2,
            3, 5, 6, 1, 4, 7, 8, 3, 3, 7,
            5, 4, 2, 3, 3, 3, 4, 3, 2, 4,
            5, 3, 3, 5, 4, 2, 4, 8, 4, 1,
            5, 3, 5, 6, 3, 3, 9, 2, 3, 4
        ],
        'routine_tasks': [
            9, 3, 3, 4, 2, 4, 7, 2, 8, 6,
            6, 4, 4, 8, 5, 5, 3, 6, 4, 4,
            7, 6, 5, 4, 6, 7, 5, 6, 6, 3,
            5, 6, 7, 4, 5, 6, 4, 4, 3, 8,
            4, 5, 2, 4, 4, 7, 3, 8, 5, 3
        ],
        'data_processing': [
            9, 2, 2, 8, 5, 1, 6, 1, 8, 1,
            7, 6, 3, 5, 2, 2, 4, 5, 3, 6,
            8, 9, 1, 2, 6, 8, 2, 4, 3, 2,
            8, 1, 9, 1, 5, 2, 3, 6, 3, 6,
            6, 3, 2, 9, 2, 6, 2, 8, 2, 2
        ],
        'accountability': [
            2, 6, 9, 3, 2, 5, 4, 8, 7, 4,
            8, 9, 7, 3, 5, 4, 6, 9, 8, 5,
            2, 6, 3, 9, 3, 5, 3, 9, 3, 10,
            4, 4, 6, 4, 6, 4, 8, 2, 7, 4,
            7, 3, 8, 4, 8, 4, 2, 5, 5, 7
        ],
        'automatability': [
            92, 18, 15, 78, 65, 12, 70, 20, 55, 35,
            68, 40, 22, 82, 25, 30, 45, 38, 18, 58,
            80, 72, 15, 20, 48, 75, 28, 25, 42, 12,
            68, 22, 78, 18, 50, 45, 22, 70, 18, 80,
            40, 48, 15, 75, 12, 65, 35, 78, 28, 20
        ]
    }

    df = pd.DataFrame(data)
    df.to_csv(csv_path, index=False)
    print(f"Created {csv_path}")
else:
    print(f"{csv_path} already exists, loading it...")

# Load the data
df = pd.read_csv(csv_path)

# Separate features and target
X = df.drop(columns=['job', 'automatability'])
y = df['automatability']

# Train on the full dataset
model = LinearRegression()
model.fit(X, y)

# Save the model
joblib.dump(model, 'automatability_model.joblib')

print("Model trained and saved as automatability_model.joblib")