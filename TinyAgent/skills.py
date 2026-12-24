import inspect
import yaml
from pathlib import Path
from .tools.native_tools import NativeTools


class Skills(NativeTools):
  """A `Tools` and `Skills` registry

  Skills are recipes. When you activate one, you get instructions
  in return on how to approach a given task. Although it is not
  a tool in the same way a calculator is one, we can still approach
  it as such since the Agent has to decide when to activate it.

  The skills are loaded progressively. As such, the name and description are
  available in the system prompt, but the full instructions are only injected
  when the agent **activates** a skill (uses it as a tool).
  """

  def add_skill(self, path: str):
    """Load a SKILL.md from a skill folder and register it as a tool."""
    skill_dir = Path(path)
    content = (skill_dir / "SKILL.md").read_text(encoding="utf-8")

    # TIER 2: Instructions - Full instructions of the main SKILL.md
    _, frontmatter, instructions = content.split("---", 2)
    meta = yaml.safe_load(frontmatter)

    # Tier 1: Catalog - Name and description of a skill
    name, self.description = meta["name"], meta["description"]

    # Tier 3: List files in the same folder that the agent can access
    extra_files = [p.name for p in skill_dir.iterdir() if p.name != "SKILL.md"]

    # When activated, return the instructions plus the folder context
    def skill(**kwargs):
      return f"""{instructions}
        Skill folder: {skill_dir}

        Available files: {extra_files}"""
                
    skill.__name__ = name
    skill.__doc__ = "A skill. " + self.description
    skill.__signature__ = inspect.Signature()
    self.add_tool(name, skill, "A skill. " + self.description)

  @property
  def prompt(self):
    return """You have specialized skills available.
    To activate a skill, call it with an empty argument object.
    Skills return instructions; they do not process the task directly."""

    