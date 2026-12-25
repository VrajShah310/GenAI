import streamlit as st
import os
from langchain_groq import ChatGroq
from dotenv import load_dotenv
load_dotenv()

llm = ChatGroq(
    model = 'openai/gpt-oss-120b',
    api_key = os.getenv('GROQ_API_KEY'),
    temperature = 0.1
)

def interview_questions(role,req_exp,req_skills,candidate_exp,candidate_skils) :
    prompt = f'''
    Act as an interview questions generator.
    Job Role for interview :{role}
    Required Experience for job : {req_exp}
    Skills required for job : {req_skills}
    Experience of candidate in relevant field : {candidate_exp}
    Candidate's skills : {candidate_skils}
    Requirements :
    - Generate 5 questions weighing 10 marks each   .
    - Generate questions as per the given conditions
    -Generate question considering the job role, skills required for it, experience 
    asked by company, candidate's experience and the skills acquired by candidate.
    -Give questions that test candidate's capabilities and check if he may contribute to the company

    Output:
    - Mention the input parameters (i.e the Job role, Required Experience,Skills required,
    Experience of candidate,Candidate's skills) on the top . then give questions 
    - Give 5 questions indexed numerically. Starting from 1'''
    questions = llm.invoke(prompt)
    return questions.content 

def LLM_Answers(questions) :
    prompt = f'''
            Act as an expert for whichever field required qith more experience than that mentioned 
            and help generate the answers for given interview questions.
            The questions have the following fields mentions in them : 
            Job role, Required Experience,Skills required,
            Experience of candidate in relevant field,Candidate's skills.
            Questions : {questions}
            Requirements :
            - The questions are made considerng the give parameters. Act as a senior expert and list the answers
              that should be expected from th candidate having his mentioned skills and experience and also satisfying company's needs.
            - Give the answers that can be realistically expected from a candidate that has the mentioned skills and experience.
            - Also consider that weightage of each question is 10 marks so answer accordingly
            Output:
            - Mention the candidate qualifications and job requirements (i.e the Job role, Required Experience,Skills required,
                Experience of candidate,Candidate's skills) on the top . then give answers 
            - Give questions and answers one afer another indexed numerically. Starting from 1
            '''
    llm_answers = llm.invoke(prompt)
    return llm_answers.content

def Evaluator(actual_answers,candidate_answers) :
    prompt = f'''
            Act as an interview answers evaluator and assess candidate answers against the actual answewrs and give him a 
            final score and grade.
            Actual Answers : {actual_answers}
            Answers given by candidates : {candidate_answers}
            The actual answers also mentions the job requirements and experience level and skill set of the candidate.
            Also consider it while assessing.
            Requirements :
            - Check the candidate answers and assess them against the actual answers.
            - While assessing also consider the candidate's experience level and skill set
            - As per the assessment give candidate a score as each question carries 10 marks. 
            - Also give a grade to the candidate. 
            - Then in brief state the skill gaps the candidate has for the job role if any.
            - Finally give the verdict that wether the candidate should be hired or not.
            Output :
            - Mention candidate score an his corresponding grade.
            - Then in brief way show his mistakes, i.e the skill gaps he has. Keep it short and simple making it easily understandable for recruiter.
            - Then give the final verdict if the candidate should be hired or not. In brief explain why such can the gaps be filled or not .

            '''
    verdict = llm.invoke(prompt)
    return verdict.content

def interviewer() :
  st.title("AI Interviewer",text_alignment = 'center')
  role = st.text_input('What is the job role for interview :')
  req_exp =st.text_input('What is the required experience range for the job role')
  req_skills =st.text_input('What are the skill requirement for the job :')
  candidate_exp =st.text_input('How many years of experience does the candidate have :')
  candidate_skils =st.text_input('What are the skills that candidate has :') 

  if 'questions' not in st.session_state :
      st.session_state.questions = None
  if 'final_result' not in st.session_state :
      st.session_state.final_result = None
  if st.button('Generate Questions') :
      if all([role,req_exp,req_skills,candidate_exp,candidate_skils]) : 
          with st.spinner('Geneating questions...'):
              st.session_state.questions = interview_questions(role,req_exp,req_skills,candidate_exp,candidate_skils)
              st.session_state.final_result = None
      else :
          st.warning('Please fill all the fields first.')
  if st.session_state.questions :
      st.subheader('Answer the following questions :')  
      st.write(st.session_state.questions)
      
      candidate_answers = ''
      for i in range(5):
         candidate_answers += f'Answer {i + 1} :\n' + st.text_area(
             f'Write answer of question {i + 1} here :') + '\n\n'
            
      submitted = st.button("Submit")

      if submitted:
          with st.spinner("Evaluating your answers..."):
                actual_answers = LLM_Answers(st.session_state.questions)
                st.session_state.final_result = Evaluator(actual_answers, candidate_answers)
  if st.session_state.final_result :
      st.subheader('Evaluation Result :') 
      st.write(st.session_state.final_result)

interviewer()