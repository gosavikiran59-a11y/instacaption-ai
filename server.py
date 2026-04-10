from fastapi import FastAPI, APIRouter, HTTPException
from dotenv import load_dotenv
from starlette.middleware.cors import CORSMiddleware
from motor.motor_asyncio import AsyncIOMotorClient
import os
import logging
from pathlib import Path
from pydantic import BaseModel, Field
from typing import List, Optional
import uuid
from datetime import datetime
from emergentintegrations.llm.chat import LlmChat, UserMessage, ImageContent
import base64

ROOT_DIR = Path(__file__).parent
load_dotenv(ROOT_DIR / '.env')

# MongoDB connection
mongo_url = os.environ.get('MONGO_URL', 'mongodb://localhost:27017')
client = AsyncIOMotorClient(mongo_url)
db = client[os.environ.get('DB_NAME', 'test_database')]

# LLM API Key
EMERGENT_LLM_KEY = os.environ.get('EMERGENT_LLM_KEY', '')

# Create the main app
app = FastAPI()

# Create a router with the /api prefix
api_router = APIRouter(prefix="/api")

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Define Models
class CaptionRequest(BaseModel):
    image_base64: Optional[str] = None
    text_prompt: Optional[str] = None
    style: str = "casual"  # casual, professional, funny, inspirational, poetic
    language: str = "english"  # english, spanish, french, german, italian, portuguese, japanese, korean, chinese
    platform: str = "instagram"  # instagram, twitter, linkedin, facebook, tiktok

class CaptionResponse(BaseModel):
    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    caption: str
    hashtags: List[str]
    style: str
    language: str
    platform: str
    image_base64: Optional[str] = None
    text_prompt: Optional[str] = None
    created_at: datetime = Field(default_factory=datetime.utcnow)

class SavedCaption(BaseModel):
    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    caption: str
    hashtags: List[str]
    style: str
    language: str
    platform: str
    image_base64: Optional[str] = None
    text_prompt: Optional[str] = None
    created_at: datetime = Field(default_factory=datetime.utcnow)

# Style prompts mapping
STYLE_PROMPTS = {
    "casual": "Write in a friendly, relaxed, and conversational tone. Use everyday language that feels approachable.",
    "professional": "Write in a polished, formal, and business-appropriate tone. Keep it refined and authoritative.",
    "funny": "Write with humor, wit, and clever wordplay. Include puns or jokes where appropriate.",
    "inspirational": "Write in an uplifting, motivational tone that encourages and empowers the reader.",
    "poetic": "Write with artistic flair, using metaphors, beautiful imagery, and lyrical language."
}

# Platform character limits and style hints
PLATFORM_HINTS = {
    "instagram": "Optimal length: 125-150 characters for engagement. Can be longer if compelling. Include emojis naturally.",
    "twitter": "Keep it under 280 characters. Be punchy and engaging. Emojis optional.",
    "linkedin": "Professional tone preferred. Can be 100-200 words. Focus on value and insights.",
    "facebook": "Conversational and engaging. 40-80 words works well. Encourage interaction.",
    "tiktok": "Short, trendy, and catchy. Use Gen-Z friendly language. 100-150 characters max."
}

# Language mapping
LANGUAGE_NAMES = {
    "english": "English",
    "spanish": "Spanish",
    "french": "French",
    "german": "German",
    "italian": "Italian",
    "portuguese": "Portuguese",
    "japanese": "Japanese",
    "korean": "Korean",
    "chinese": "Simplified Chinese",
    "marathi": "Marathi",
    "hindi": "Hindi"
}

@api_router.get("/")
async def root():
    return {"message": "AI Caption Generator API"}

@api_router.post("/generate-caption", response_model=CaptionResponse)
async def generate_caption(request: CaptionRequest):
    if not request.image_base64 and not request.text_prompt:
        raise HTTPException(status_code=400, detail="Please provide either an image or a text prompt")
    
    if not EMERGENT_LLM_KEY:
        raise HTTPException(status_code=500, detail="LLM API key not configured")
    
    try:
        # Build the system message
        style_instruction = STYLE_PROMPTS.get(request.style, STYLE_PROMPTS["casual"])
        platform_hint = PLATFORM_HINTS.get(request.platform, PLATFORM_HINTS["instagram"])
        language_name = LANGUAGE_NAMES.get(request.language, "English")
        
        system_message = f"""You are a creative social media caption writer. Your task is to generate engaging captions for {request.platform}.

Style: {style_instruction}
Platform Guidelines: {platform_hint}
Language: Write the caption in {language_name}.

IMPORTANT: Your response MUST be in this exact JSON format:
{{
    "caption": "Your generated caption here",
    "hashtags": ["hashtag1", "hashtag2", "hashtag3", "hashtag4", "hashtag5"]
}}

Generate 5-10 relevant hashtags. Do NOT include the # symbol in the hashtags array.
Do not include any other text outside the JSON."""

        # Initialize LLM chat
        chat = LlmChat(
            api_key=EMERGENT_LLM_KEY,
            session_id=str(uuid.uuid4()),
            system_message=system_message
        ).with_model("openai", "gpt-4o")

        # Build user message
        user_text = ""
        if request.text_prompt:
            user_text = f"Generate a caption based on this description: {request.text_prompt}"
        else:
            user_text = "Generate a caption for this image."

        # Create message with or without image
        if request.image_base64:
            # Clean the base64 string (remove data URL prefix if present)
            image_data = request.image_base64
            if ',' in image_data:
                image_data = image_data.split(',')[1]
            
            image_content = ImageContent(image_base64=image_data)
            user_message = UserMessage(
                text=user_text,
                file_contents=[image_content]
            )
        else:
            user_message = UserMessage(text=user_text)

        # Get response from LLM
        response = await chat.send_message(user_message)
        logger.info(f"LLM Response: {response}")

        # Parse the response
        import json
        try:
            # Try to extract JSON from the response
            response_text = response.strip()
            # Handle markdown code blocks
            if response_text.startswith('```'):
                lines = response_text.split('\n')
                response_text = '\n'.join(lines[1:-1])
            
            parsed = json.loads(response_text)
            caption = parsed.get('caption', '')
            hashtags = parsed.get('hashtags', [])
        except json.JSONDecodeError:
            # Fallback: use the raw response as caption
            caption = response.strip()
            hashtags = ["socialmedia", "caption", "content", "viral", "trending"]

        # Create response object
        caption_response = CaptionResponse(
            caption=caption,
            hashtags=hashtags,
            style=request.style,
            language=request.language,
            platform=request.platform,
            image_base64=request.image_base64[:100] + "..." if request.image_base64 and len(request.image_base64) > 100 else request.image_base64,
            text_prompt=request.text_prompt
        )

        return caption_response

    except Exception as e:
        logger.error(f"Error generating caption: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Error generating caption: {str(e)}")

@api_router.post("/save-caption", response_model=SavedCaption)
async def save_caption(caption: SavedCaption):
    try:
        caption_dict = caption.dict()
        caption_dict['created_at'] = datetime.utcnow()
        await db.captions.insert_one(caption_dict)
        return caption
    except Exception as e:
        logger.error(f"Error saving caption: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Error saving caption: {str(e)}")

@api_router.get("/captions", response_model=List[SavedCaption])
async def get_captions():
    try:
        captions = await db.captions.find().sort("created_at", -1).to_list(100)
        return [SavedCaption(**caption) for caption in captions]
    except Exception as e:
        logger.error(f"Error fetching captions: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Error fetching captions: {str(e)}")

@api_router.delete("/captions/{caption_id}")
async def delete_caption(caption_id: str):
    try:
        result = await db.captions.delete_one({"id": caption_id})
        if result.deleted_count == 0:
            raise HTTPException(status_code=404, detail="Caption not found")
        return {"message": "Caption deleted successfully"}
    except HTTPException:
        # Re-raise HTTPExceptions (like 404) without modification
        raise
    except Exception as e:
        logger.error(f"Error deleting caption: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Error deleting caption: {str(e)}")

# Include the router in the main app
app.include_router(api_router)

app.add_middleware(
    CORSMiddleware,
    allow_credentials=True,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.on_event("shutdown")
async def shutdown_db_client():
    client.close()
