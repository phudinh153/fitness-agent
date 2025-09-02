from pydantic_ai import Agent, RunContext
import asyncio
from pydantic import BaseModel, Field
from typing import Optional
from dataclasses import dataclass


@dataclass
class UserDependencies:
    user_id: int
    name: str
    height: int
    weight: int
    age: int
    gender: str
    activity_level: str


class AgentOutput(BaseModel):
    support_advice: Optional[str] = Field(
        default=None, description="The support advice for the user."
    )
    tdee: Optional[int] = Field(
        default=None, description="The total daily energy expenditure of the user, dont return this field if not needed"
    )


support_agent = Agent(
    model="gemini-2.5-flash-lite",
    deps_type=UserDependencies,
    system_prompt=(
        "You are a fitness assistant in our app that "
        "can answer questions about health and fitness"
    ),
    output_type=AgentOutput,
)


@support_agent.system_prompt
async def system_prompt(ctx: RunContext[UserDependencies]):
    user_name = ctx.deps.name
    return f"The user name is {user_name}."


@support_agent.tool
async def get_user_info(ctx: RunContext[UserDependencies]):
    "Return the information of the user."
    return {
        "name": ctx.deps.name,
        "height": ctx.deps.height,
        "weight": ctx.deps.weight,
        "age": ctx.deps.age,
        "gender": ctx.deps.gender,
        "activity_level": ctx.deps.activity_level,
    }


async def main():
    deps = UserDependencies(
        user_id=1,
        name="John Doe",
        height=180,
        weight=70,
        age=25,
        gender="male",
        activity_level="moderate",
    )
    # result = await support_agent.run("What you can do for me?", deps=deps)
    # print(result.output)

    result = await support_agent.run("Calculate my TDEE", deps=deps)
    print(result.output)


if __name__ == "__main__":
    asyncio.run(main())
