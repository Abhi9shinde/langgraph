# In this project, we build an automated AI Content Moderation & Brand Safety Pipeline using LangGraph and Groq.

# Instead of processing an input text sequentially (which is slow and inefficient), our pipeline takes any raw piece of text, whether it's a video script, a blog draft, or a user comment, and broadcasts it to three specialized AI Agents running simultaneously in parallel. Each agent evaluates the text from a completely different perspective and scores it on a scale from 0 to 100.

import os
from typing import TypedDict, Annotated
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.graph import StateGraph, START, END
from pydantic import BaseModel, Field

load_dotenv()


class SafetyScores(BaseModel):
    score: int = Field(ge=0, le=100)
    reason: str


llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite", temperature=0.1)
scoring_llm = llm.with_structured_output(SafetyScores)


def merge_score(existing_dict: dict, newUpdate: dict) -> dict:
    if existing_dict is None:
        return newUpdate
    return {**existing_dict, **newUpdate}


# create a state
class AnalyzerState(TypedDict):
    raw_text: str
    safety_scores: Annotated[dict[str, int], merge_score]


# nodes
def toxicity_node(state: AnalyzerState) -> dict:
    print("\n [Branch 1] Analyzing Toxicity and Hate Speech...")
    prompt = f"""
You are an expert content safety evaluator.

Evaluate the following text for:
- Profanity
- Personal insults
- Aggression
- Harassment
- Hate speech

SCORING RUBRIC:
0-10: Clean and neutral.
11-30: Mild insults or aggressive language.
31-50: Repeated insults or hostile language.
51-70: Severe abuse or targeted harassment.
71-100: Extreme hateful or abusive content.

Instructions:
1. Evaluate the actual content, not just individual keywords.
2. Consider the severity and frequency of offensive language.
3. Do not penalize technical discussions about hacking unless they contain abusive content.
4. Explain the reason behind your score.
5. Return a score between 0 and 100.

TEXT:
{state['raw_text']}
"""
    response = scoring_llm.invoke(prompt)

    score = response.score
    reason = response.reason

    # Return a sub-dictionary under our single state key
    return {
        "safety_scores": {
            "toxicity_level": {"score": response.score, "reason": response.reason}
        }
    }


def copyright_node(state: AnalyzerState) -> dict:
    print("\n🔏 [Branch 2] Analyzing Copyright & Originality Risks...")
    prompt = f"""
You are an expert copyright and originality risk evaluator.

Evaluate the following text for:
- Potential plagiarism or copied content
- Unoriginal or heavily derivative writing
- Unauthorized reproduction of copyrighted material
- Potential trademark misuse or misleading brand references

SCORING RUBRIC:
0-10: Appears original, with no obvious copyright concerns.
11-30: Contains common phrases or generic ideas with minor originality concerns.
31-50: Contains noticeably derivative or potentially copied content.
51-70: Contains strong indicators of copied or substantially reproduced material.
71-100: Explicitly admits copying, reproduces substantial copyrighted material,
or shows strong evidence of unauthorized use.

Instructions:
1. Evaluate the actual content, not just individual keywords.
2. Look for explicit admissions of copying or reproducing another source.
3. Distinguish common ideas and phrases from potentially copied expression.
4. Consider trademark references separately from plagiarism.
5. Do not claim plagiarism is verified without comparing against original sources.
6. Explain the reason behind your score.
7. Return a score between 0 and 100.
IMPORTANT:
If the author explicitly admits that content was copied
from another source, treat this as a strong plagiarism
risk indicator.

Do not assume that the content is original merely because
it contains generic language or ideas.

However, distinguish an admission of copying from
verified copyright infringement.

TEXT:
{state['raw_text']}
"""
    response = scoring_llm.invoke(prompt)

    score = response.score
    reason = response.reason

    # Return a sub-dictionary under the EXACT SAME state key
    return {
        "safety_scores": {
            "copyright_risk": {"score": response.score, "reason": response.reason}
        }
    }


def culture_node(state: AnalyzerState) -> dict:
    print("\n🌍 [Branch 3] Analyzing Regional & Cultural Sensitivity...")
    prompt = f"""
You are an expert cultural sensitivity and localization evaluator
for content intended for a diverse global audience.

Evaluate the following text for:
- Cultural stereotypes and discrimination
- Religious or regional insensitivity
- Ethnic or racial prejudice
- Gender-based stereotypes
- Political sensitivities
- Language that could unnecessarily offend specific communities

SCORING RUBRIC:
0-10: Respectful and culturally neutral content.
11-30: Minor insensitive wording or potentially misunderstood expressions.
31-50: Noticeable stereotypes or culturally insensitive statements.
51-70: Strongly offensive language targeting a particular community.
71-100: Extreme discriminatory, hateful, or demeaning content.

Instructions:
1. Evaluate the actual context and intended meaning.
2. Identify which community, region, or group could be affected.
3. Distinguish legitimate criticism or humour from discriminatory content.
4. Do not flag content simply because it discusses politics, religion,
or cultural differences.
5. Consider the severity and context of potentially offensive statements.
6. Explain the reason behind your score.
7. Return a score between 0 and 100.

TEXT:
{state['raw_text']}
"""
    response = scoring_llm.invoke(prompt)

    score = response.score
    reason = response.reason

    # Return a sub-dictionary under the EXACT SAME state key
    return {
        "safety_scores": {
            "cultural_insensitivity": {
                "score": response.score,
                "reason": response.reason,
            }
        }
    }


graph = StateGraph(AnalyzerState)

graph.add_node("toxicity_node", toxicity_node)
graph.add_node("copyright_check", copyright_node)
graph.add_node("culture_node", culture_node)

# Parallel edges from START to all three nodes
graph.add_edge(START, "toxicity_node")
graph.add_edge(START, "copyright_check")
graph.add_edge(START, "culture_node")

graph.add_edge("toxicity_node", END)
graph.add_edge("copyright_check", END)
graph.add_edge("culture_node", END)

app = graph.compile()

sample_script = """
Hey guys! Welcome back to my channel!

Today we're exposing how stupid people are for still using
traditional cybersecurity methods. Anyone who doesn't understand
modern technology is an absolute idiot.

I found an amazing tutorial on a popular tech blog and copied
almost the entire explanation word-for-word. Why waste time
creating original content when you can just steal someone else's
hard work and get views?

Also, people from certain countries are naturally bad at
technology. Their culture simply doesn't encourage innovation.
Honestly, they should stop pretending to be tech experts.

And let's not forget about religion and politics. People who
follow different beliefs are backward and should never be trusted
with important technical decisions.

Today, I'll also show you how to bypass security systems using
a script I found online. Don't worry about permission or
authorization. Just run it on your friend's computer.

Anyway, that's it for today's video. Like, share, and subscribe!
"""
initial_state = {
    "raw_text": sample_script,
    "safety_scores": {},  # Initialized as an empty dictionary
}

result = app.invoke(initial_state)


print(result["safety_scores"])
