import asyncio
import base64
import io
import json
import re
import sys
from pathlib import Path

from PIL import Image

from azure.identity.aio import AzureCliCredential
from azure.ai.projects.aio import AIProjectClient
from agent_framework import Content, Message
from agent_framework.azure import AzureOpenAIResponsesClient
from pydantic import BaseModel
from dotenv import load_dotenv

load_dotenv()

US_ENDPOINT = "https://techn-mm0nyufs-eastus2.services.ai.azure.com/api/projects/techn-mm0nyufs-eastus2_project"

class DetectionResult(BaseModel):
    bike: bool
    helmet: bool
    vehicle_number: str | None


INSTRUCTIONS = (
    "You will be provided with an image. "
    "Detect whether there is a motorcycle/bike in the image and whether a person is wearing a helmet. "
    "Set bike to true if a motorcycle/bike is present, false otherwise. "
    "Set helmet to true if a person is wearing a helmet, false otherwise. "
    "If a vehicle number plate is visible, read the text and set vehicle_number to it. "
    "The vehicle_number MUST be a plain string with no spaces, dashes, hyphens, or newlines — only alphanumeric characters (e.g. 'MH12AB1234', not 'MH-12-AB-1234'). "
    "If no number plate is visible or readable, set vehicle_number to null. "
    'You MUST respond with ONLY valid JSON in this exact format: {"bike": true, "helmet": false, "vehicle_number": "AB12CD3456"}. '
    "No other text, no explanation, just the JSON object."
)


def load_image_base64(image_path: str, max_size: int = 512, quality: int = 50) -> str:
    """Load, compress, and return base64 string."""
    img = Image.open(image_path)
    if img.mode in ("RGBA", "P"):
        img = img.convert("RGB")
    img.thumbnail((max_size, max_size))

    buffer = io.BytesIO()
    img.save(buffer, format="JPEG", quality=quality, optimize=True)
    image_data = buffer.getvalue()
    print(f"Compressed image size: {len(image_data) / 1024:.1f} KB")

    return base64.b64encode(image_data).decode("utf-8")


async def detect_helmet(image_path: str) -> DetectionResult:
    credential = AzureCliCredential()
    project_client = AIProjectClient(
        endpoint=US_ENDPOINT,
        credential=credential,
    )

    client = AzureOpenAIResponsesClient(
        project_client=project_client,
        deployment_name="gpt-4.1",
    )

    image_base64 = load_image_base64(image_path)
    image_uri = f"data:image/jpeg;base64,{image_base64}"

    message = Message(
        role="user",
        contents=[
            Content.from_text(text="Analyze this image for helmet detection."),
            Content.from_uri(uri=image_uri, media_type="image/jpeg"),
        ],
    )

    agent = client.as_agent(name="HelmetDetector", instructions=INSTRUCTIONS)
    response = await agent.run(message)

    raw = response.text.strip()
    # Strip markdown code fences if present
    match = re.search(r'\{.*\}', raw, re.DOTALL)
    json_str = match.group(0) if match else raw
    result = DetectionResult.model_validate(json.loads(json_str))

    await project_client.close()
    await credential.close()

    return result


async def main():
    if len(sys.argv) < 2:
        print("Usage: python helmet_detection_agent.py <image_path>")
        sys.exit(1)

    image_path = sys.argv[1]
    if not Path(image_path).exists():
        print(f"Error: File not found: {image_path}")
        sys.exit(1)

    print(f"Analyzing image: {image_path}")
    result = await detect_helmet(image_path)
    print(f"Bike detected: {result.bike}")
    print(f"Helmet detected: {result.helmet}")
    print(f"Vehicle number: {result.vehicle_number}")


if __name__ == "__main__":
    asyncio.run(main())
