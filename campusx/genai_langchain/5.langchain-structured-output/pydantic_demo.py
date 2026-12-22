from pydantic import BaseModel, EmailStr, Field


class Student(BaseModel):
    name: str = "nitish"
    age: int | None = None
    email: EmailStr
    cgpa: float = Field(
        gt=0,
        lt=10,
        default=5,
        description="A decimal value representing the cgpa of the student",
    )


new_student = {"age": 32, "email": "abc@gmail.com"}
print(new_student)
student = Student(**new_student)
print(student)
student_dict = dict(student)
print(student_dict)
print(student_dict["age"])

student_json = student.model_dump_json()
print(student_json)
