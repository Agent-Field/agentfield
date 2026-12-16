"""
Media Provider Abstraction for AgentField

Provides a unified interface for different media generation backends:
- Fal.ai (Flux, SDXL, Whisper, TTS, Video models)
- MiniMax (Media generation)
- OpenRouter (via LiteLLM)
- OpenAI DALL-E (via LiteLLM)
- WaveSpeedAI (Image, TTS, Video models)
- Future: ElevenLabs, Replicate, etc.

Each provider implements the same interface, making it easy to swap
backends or add new ones without changing agent code.
"""

import ipaddress
import json
import re
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Tuple, Union
from urllib.parse import quote, urlparse

from agentfield import openrouter_retry
from agentfield.openrouter_attribution import merge_attribution_headers
from agentfield.multimodal_response import (
    AudioOutput,
    FileOutput,
    ImageOutput,
    MultimodalResponse,
    VideoOutput,
)


MINIMAX_GLOBAL_BASE_URL = "https://api.minimax.io/v1"
MINIMAX_CN_BASE_URL = "https://api.minimaxi.com/v1"
MINIMAX_H3_IMAGE_MODELS = {"MiniMax-H3-Image", "MiniMax-H3-Image-Highspeed"}
MINIMAX_H3_MODEL = "MiniMax-H3"
MINIMAX_H3_VIDEO_METADATA: Dict[str, Any] = {
    "release_date": "2026-07-31",
    "api_version": "v2",
    "input_modes": [
        "text_to_video",
        "image_to_video",
        "first_last_frame_to_video",
        "reference_to_video",
    ],
    "input_modalities": ["text", "image", "video", "audio"],
    "output_modalities": ["video", "audio"],
    "resolutions": ["768P", "2K"],
    "duration_seconds": {"min": 4, "max": 15, "integer": True},
    "pricing": {
        "global_en": {
            "currency": "USD",
            "output_video": {
                "unit": "second",
                "rates": {"768P": 0.08, "2K": 0.13},
            },
            "input_reference_video": {
                "unit": "second",
                "rates": {"768P": 0.08, "2K": 0.13},
            },
            "input_reference_audio": {"free": True},
            "input_reference_images": {
                "unit": "image",
                "free_count": 5,
                "additional_image": 0.04,
            },
        },
        "cn_zh": {
            "currency": "CNY",
            "output_video": {
                "unit": "second",
                "rates": {"768P": 0.5, "2K": 0.8},
            },
            "input_reference_video": {
                "unit": "second",
                "rates": {"768P": 0.5, "2K": 0.8},
            },
            "input_reference_audio": {"free": True},
            "input_reference_images": {
                "unit": "image",
                "free_count": 5,
                "additional_image": 0.2,
            },
        },
    },
}


# Fal image size presets
FalImageSize = Literal[
    "square_hd",  # 1024x1024
    "square",  # 512x512
    "portrait_4_3",  # 768x1024
    "portrait_16_9",  # 576x1024
    "landscape_4_3",  # 1024x768
    "landscape_16_9",  # 1024x576
]


class MediaProvider(ABC):
    """
    Abstract base class for media generation providers.

    Subclass this to add support for new image/audio generation backends.
    """

    @property
    @abstractmethod
    def name(self) -> str:
        """Provider name for identification."""
        pass

    @property
    @abstractmethod
    def supported_modalities(self) -> List[str]:
        """List of supported modalities: 'image', 'audio', 'video'."""
        pass

    @abstractmethod
    async def generate_image(
        self,
        prompt: str,
        model: Optional[str] = None,
        size: str = "1024x1024",
        quality: str = "standard",
        **kwargs,
    ) -> MultimodalResponse:
        """
        Generate an image from a text prompt.

        Args:
            prompt: Text description of the image
            model: Model to use (provider-specific)
            size: Image dimensions or preset
            quality: Quality level
            **kwargs: Provider-specific options

        Returns:
            MultimodalResponse with generated image(s)
        """
        pass

    @abstractmethod
    async def generate_audio(
        self,
        text: str,
        model: Optional[str] = None,
        voice: str = "alloy",
        format: str = "wav",
        *,
        system: Optional[str] = None,
        **kwargs,
    ) -> MultimodalResponse:
        """
        Generate audio/speech from text.

        Args:
            text: Text to convert to speech
            model: TTS model to use
            voice: Voice identifier
            format: Audio format
            system: Optional system instructions for providers/models that
                support chat-style audio generation
            **kwargs: Provider-specific options

        Returns:
            MultimodalResponse with generated audio
        """
        pass

    async def generate_video(
        self,
        prompt: str,
        model: Optional[str] = None,
        image_url: Optional[str] = None,
        **kwargs,
    ) -> MultimodalResponse:
        """
        Generate video from text or image.

        Args:
            prompt: Text description for video
            model: Video model to use
            image_url: Optional input image for image-to-video
            **kwargs: Provider-specific options

        Returns:
            MultimodalResponse with generated video
        """
        raise NotImplementedError(f"{self.name} does not support video generation")

    async def generate_music(
        self,
        prompt: str,
        model: Optional[str] = None,
        duration: Optional[int] = None,
        **kwargs,
    ) -> MultimodalResponse:
        """
        Generate music from a text prompt.

        Args:
            prompt: Text description of the music to generate
            model: Music generation model to use
            duration: Duration in seconds
            **kwargs: Provider-specific options

        Returns:
            MultimodalResponse with generated audio
        """
        raise NotImplementedError(f"{self.name} does not support music generation")


class FalProvider(MediaProvider):
    """
    Fal.ai provider for image, audio, and video generation.

    Image Models:
    - fal-ai/flux/dev - FLUX.1 [dev], 12B params, high quality (default)
    - fal-ai/flux/schnell - FLUX.1 [schnell], fast 1-4 step generation
    - fal-ai/flux-pro/v1.1-ultra - FLUX Pro Ultra, up to 2K resolution
    - fal-ai/fast-sdxl - Fast SDXL
    - fal-ai/recraft-v3 - SOTA text-to-image
    - fal-ai/stable-diffusion-v35-large - SD 3.5 Large

    Video Models:
    - fal-ai/minimax-video/image-to-video - Image to video
    - fal-ai/luma-dream-machine - Luma Dream Machine
    - fal-ai/kling-video/v1/standard/text-to-video - Kling 1.0 text to video

    Audio Models:
    - fal-ai/whisper - Speech to text
    - Custom TTS deployments

    Requires FAL_KEY environment variable or explicit api_key.

    Example:
        provider = FalProvider(api_key="...")

        # Generate image
        result = await provider.generate_image(
            "A sunset over mountains",
            model="fal-ai/flux/dev",
            image_size="landscape_16_9",
            num_images=2
        )
        result.images[0].save("sunset.png")

        # Generate video from image
        result = await provider.generate_video(
            "Camera slowly pans across the scene",
            model="fal-ai/minimax-video/image-to-video",
            image_url="https://example.com/image.jpg"
        )
    """

    def __init__(self, api_key: Optional[str] = None):
        """
        Initialize Fal provider.

        Args:
            api_key: Fal.ai API key. If not provided, uses FAL_KEY env var.
        """
        self._api_key = api_key
        self._client = None

    @property
    def name(self) -> str:
        return "fal"

    @property
    def supported_modalities(self) -> List[str]:
        return ["image", "audio", "video"]

    def _get_client(self):
        """Lazy initialization of fal client."""
        if self._client is None:
            try:
                import fal_client

                if self._api_key:
                    import os

                    os.environ["FAL_KEY"] = self._api_key

                self._client = fal_client
            except ImportError:
                raise ImportError(
                    "fal-client is not installed. Install it with: pip install fal-client"
                )
        return self._client

    def _parse_image_size(self, size: str) -> Union[str, Dict[str, int]]:
        """
        Parse image size into fal format.

        Args:
            size: Either a preset like "landscape_16_9" or dimensions like "1024x768"

        Returns:
            Fal-compatible image_size (string preset or dict with width/height)
        """
        # Check if it's a fal preset
        fal_presets = {
            "square_hd",
            "square",
            "portrait_4_3",
            "portrait_16_9",
            "landscape_4_3",
            "landscape_16_9",
        }
        if size in fal_presets:
            return size

        # Parse WxH format
        if "x" in size.lower():
            parts = size.lower().split("x")
            try:
                width, height = int(parts[0]), int(parts[1])
                return {"width": width, "height": height}
            except ValueError:
                pass

        # Default to square_hd
        return "square_hd"

    async def generate_image(
        self,
        prompt: str,
        model: Optional[str] = None,
        size: str = "square_hd",
        quality: str = "standard",
        num_images: int = 1,
        seed: Optional[int] = None,
        guidance_scale: Optional[float] = None,
        num_inference_steps: Optional[int] = None,
        **kwargs,
    ) -> MultimodalResponse:
        """
        Generate image using Fal.ai.

        Args:
            prompt: Text prompt for image generation
            model: Fal model ID (defaults to "fal-ai/flux/dev")
            size: Image size - preset ("square_hd", "landscape_16_9") or "WxH"
            quality: "standard" (25 steps) or "hd" (50 steps)
            num_images: Number of images to generate (1-4)
            seed: Random seed for reproducibility
            guidance_scale: Guidance scale for generation
            num_inference_steps: Override inference steps
            **kwargs: Additional fal-specific parameters

        Returns:
            MultimodalResponse with generated images

        Example:
            result = await provider.generate_image(
                "A cyberpunk cityscape at night",
                model="fal-ai/flux/dev",
                size="landscape_16_9",
                num_images=2,
                seed=42
            )
        """
        client = self._get_client()

        # Default model
        if model is None:
            model = "fal-ai/flux/dev"

        # Parse image size
        image_size = self._parse_image_size(size)

        # Determine inference steps based on quality
        if num_inference_steps is None:
            num_inference_steps = 25 if quality == "standard" else 50

        # Build request arguments
        fal_args: Dict[str, Any] = {
            "prompt": prompt,
            "image_size": image_size,
            "num_images": num_images,
            "num_inference_steps": num_inference_steps,
        }

        # Add optional parameters
        if seed is not None:
            fal_args["seed"] = seed
        if guidance_scale is not None:
            fal_args["guidance_scale"] = guidance_scale

        # Merge any additional kwargs
        fal_args.update(kwargs)

        try:
            # Use subscribe_async for queue-based reliable execution
            result = await client.subscribe_async(
                model,
                arguments=fal_args,
                with_logs=False,
            )

            # Extract images from result
            images = []
            if "images" in result:
                for img_data in result["images"]:
                    url = img_data.get("url")
                    # width, height, content_type available but not used currently
                    # _width = img_data.get("width")
                    # _height = img_data.get("height")
                    # _content_type = img_data.get("content_type", "image/png")

                    if url:
                        images.append(
                            ImageOutput(
                                url=url,
                                b64_json=None,
                                revised_prompt=prompt,
                            )
                        )

            # Also check for single image response
            if "image" in result and not images:
                img_data = result["image"]
                url = img_data.get("url") if isinstance(img_data, dict) else img_data
                if url:
                    images.append(
                        ImageOutput(url=url, b64_json=None, revised_prompt=prompt)
                    )

            return MultimodalResponse(
                text=prompt,
                audio=None,
                images=images,
                files=[],
                raw_response=result,
            )

        except Exception as e:
            from agentfield.logger import log_error

            log_error(f"Fal image generation failed: {e}")
            raise

    async def generate_audio(
        self,
        text: str,
        model: Optional[str] = None,
        voice: Optional[str] = None,
        format: str = "wav",
        ref_audio_url: Optional[str] = None,
        speed: float = 1.0,
        system: Optional[str] = None,
        **kwargs,
    ) -> MultimodalResponse:
        """
        Generate audio using Fal.ai TTS models.

        For voice cloning, provide a ref_audio_url with a sample of the voice.

        Args:
            text: Text to convert to speech
            model: Fal TTS model (provider-specific)
            voice: Voice identifier or preset
            format: Audio format (wav, mp3)
            ref_audio_url: URL to reference audio for voice cloning
            speed: Speech speed multiplier
            **kwargs: Additional fal-specific parameters (gen_text, ref_text, etc.)

        Returns:
            MultimodalResponse with generated audio

        Note:
            Fal has various TTS models with different APIs. Check the specific
            model documentation for available parameters.
        """
        client = self._get_client()

        # Build request arguments based on model
        fal_args: Dict[str, Any] = {}

        # Common patterns for fal TTS models
        if "gen_text" not in kwargs:
            fal_args["gen_text"] = text
        if ref_audio_url:
            fal_args["ref_audio_url"] = ref_audio_url
        if voice and voice.startswith("http"):
            fal_args["ref_audio_url"] = voice

        # Merge additional kwargs
        fal_args.update(kwargs)
        response_format = kwargs.get("output_format") or kwargs.get("response_format")
        output_format = response_format if isinstance(response_format, str) else format

        try:
            result = await client.subscribe_async(
                model,
                arguments=fal_args,
                with_logs=False,
            )

            # Extract audio from result - fal returns audio in various formats
            audio = None
            audio_url = None

            # Check common response patterns
            if "audio_url" in result:
                audio_url = result["audio_url"]
            elif "audio" in result:
                audio_data = result["audio"]
                if isinstance(audio_data, dict):
                    audio_url = audio_data.get("url")
                elif isinstance(audio_data, str):
                    audio_url = audio_data

            if audio_url:
                audio = AudioOutput(
                    url=audio_url,
                    data=None,
                    format=output_format,
                )

            return MultimodalResponse(
                text=text,
                audio=audio,
                images=[],
                files=[],
                raw_response=result,
            )

        except Exception as e:
            from agentfield.logger import log_error

            log_error(f"Fal audio generation failed: {e}")
            raise

    async def generate_video(
        self,
        prompt: str,
        model: Optional[str] = None,
        image_url: Optional[str] = None,
        duration: Optional[float] = None,
        **kwargs,
    ) -> MultimodalResponse:
        """
        Generate video using Fal.ai video models.

        Args:
            prompt: Text description for the video
            model: Fal video model (defaults to "fal-ai/minimax-video/image-to-video")
            image_url: Input image URL for image-to-video models
            duration: Video duration in seconds (model-dependent)
            **kwargs: Additional fal-specific parameters

        Returns:
            MultimodalResponse with video in files list

        Example:
            # Image to video
            result = await provider.generate_video(
                "Camera slowly pans across the mountain landscape",
                model="fal-ai/minimax-video/image-to-video",
                image_url="https://example.com/mountain.jpg"
            )

            # Text to video
            result = await provider.generate_video(
                "A cat playing with yarn",
                model="fal-ai/kling-video/v1/standard/text-to-video"
            )
        """
        client = self._get_client()

        # Default model
        if model is None:
            model = "fal-ai/minimax-video/image-to-video"

        # Build request arguments
        fal_args: Dict[str, Any] = {
            "prompt": prompt,
        }

        if image_url:
            fal_args["image_url"] = image_url
        if duration:
            fal_args["duration"] = duration

        # Merge additional kwargs
        fal_args.update(kwargs)

        try:
            result = await client.subscribe_async(
                model,
                arguments=fal_args,
                with_logs=False,
            )

            # Extract video from result
            files = []
            video_url = None

            # Check common response patterns
            if "video_url" in result:
                video_url = result["video_url"]
            elif "video" in result:
                video_data = result["video"]
                if isinstance(video_data, dict):
                    video_url = video_data.get("url")
                elif isinstance(video_data, str):
                    video_url = video_data

            if video_url:
                files.append(
                    FileOutput(
                        url=video_url,
                        data=None,
                        mime_type="video/mp4",
                        filename="generated_video.mp4",
                    )
                )

            # Create VideoOutput from the file data
            videos = []
            for f in files:
                videos.append(
                    VideoOutput(
                        url=f.url,
                        data=f.data,
                        mime_type=f.mime_type or "video/mp4",
                        filename=f.filename,
                    )
                )

            return MultimodalResponse(
                text=prompt,
                audio=None,
                images=[],
                files=files,  # Keep for backward compat
                videos=videos,
                raw_response=result,
            )

        except Exception as e:
            from agentfield.logger import log_error

            log_error(f"Fal video generation failed: {e}")
            raise

    async def transcribe_audio(
        self,
        audio_url: str,
        model: str = "fal-ai/whisper",
        language: Optional[str] = None,
        **kwargs,
    ) -> MultimodalResponse:
        """
        Transcribe audio to text using Fal's Whisper model.

        Args:
            audio_url: URL to audio file to transcribe
            model: Whisper model (defaults to "fal-ai/whisper")
            language: Optional language hint
            **kwargs: Additional parameters

        Returns:
            MultimodalResponse with transcribed text
        """
        client = self._get_client()

        fal_args: Dict[str, Any] = {
            "audio_url": audio_url,
        }
        if language:
            fal_args["language"] = language
        fal_args.update(kwargs)

        try:
            result = await client.subscribe_async(
                model,
                arguments=fal_args,
                with_logs=False,
            )

            # Extract text from result
            text = ""
            if "text" in result:
                text = result["text"]
            elif "transcription" in result:
                text = result["transcription"]

            return MultimodalResponse(
                text=text,
                audio=None,
                images=[],
                files=[],
                raw_response=result,
            )

        except Exception as e:
            from agentfield.logger import log_error

            log_error(f"Fal transcription failed: {e}")
            raise


class MiniMaxProvider(MediaProvider):
    """MiniMax media generation provider."""

    DEFAULT_VIDEO_MODEL = MINIMAX_H3_MODEL
    H3_MODEL_METADATA = {MINIMAX_H3_MODEL: MINIMAX_H3_VIDEO_METADATA}
    H3_CONTENT_TYPES = {"text", "image_url", "video_url", "audio_url"}
    H3_CONTENT_ROLES = {
        "first_frame",
        "last_frame",
        "reference_image",
        "reference_video",
        "reference_audio",
    }
    H3_RATIOS = {"adaptive", "21:9", "16:9", "4:3", "1:1", "3:4", "9:16"}
    H3_TASK_STATUSES = {
        "queued",
        "running",
        "succeeded",
        "failed",
        "cancelled",
    }
    H3_TASK_TYPES = {"generation", "h3_context_ir", "regeneration"}
    H3_MAX_REQUEST_BODY_BYTES = 64 * 1024 * 1024

    def __init__(
        self,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
    ):
        import os

        self._api_key = api_key
        configured_base_url = (
            base_url or os.environ.get("MINIMAX_BASE_URL") or MINIMAX_GLOBAL_BASE_URL
        )
        self._base_url = configured_base_url.rstrip("/")

    @property
    def name(self) -> str:
        return "minimax"

    @property
    def supported_modalities(self) -> List[str]:
        return ["video", "music", "audio", "image"]

    @property
    def video_model_metadata(self) -> Dict[str, Dict[str, Any]]:
        """Return provider-owned metadata for supported video models."""
        return self.H3_MODEL_METADATA

    async def generate_image(
        self,
        prompt: str,
        model: Optional[str] = None,
        size: str = "1024x1024",
        quality: str = "standard",
        subject_reference: Optional[Any] = None,
        aspect_ratio: Optional[str] = None,
        width: Optional[int] = None,
        height: Optional[int] = None,
        response_format: str = "url",
        seed: Optional[int] = None,
        n: Optional[int] = None,
        prompt_optimizer: Optional[bool] = None,
        **kwargs,
    ) -> MultimodalResponse:
        """Generate images via the MiniMax image API.

        For legacy models, URL responses last 24 hours and ``b64_json`` is accepted
        as the unified SDK alias for MiniMax's ``base64`` response format.
        """
        import os

        import aiohttp

        api_key = self._api_key or os.environ.get("MINIMAX_API_KEY")
        if not api_key:
            raise ValueError(
                "MiniMax API key required. Set MINIMAX_API_KEY or pass api_key "
                "to MiniMaxProvider."
            )

        send_model = self._strip_prefix(
            model if model is not None else "image-01"
        ).strip()
        if not send_model:
            raise ValueError("MiniMax image generation requires a model")

        normalized_format = (
            "base64" if response_format == "b64_json" else response_format
        )
        if normalized_format not in {"url", "base64"}:
            raise ValueError("MiniMax image response_format must be url or base64")

        body: Dict[str, Any] = {
            "model": send_model,
            "prompt": prompt,
            "response_format": normalized_format,
        }
        if send_model in MINIMAX_H3_IMAGE_MODELS:
            if subject_reference is not None or seed is not None:
                raise ValueError(
                    "MiniMax H3 text-to-image does not support subject_reference or seed"
                )
            if width is not None or height is not None:
                raise ValueError(
                    "Use size='WIDTHxHEIGHT' for MiniMax H3 image dimensions"
                )
            if prompt_optimizer is not None:
                if "disable_prompt_enhanced" in kwargs:
                    raise ValueError(
                        "Specify either prompt_optimizer or disable_prompt_enhanced"
                    )
                kwargs["disable_prompt_enhanced"] = not prompt_optimizer
            if kwargs.pop("stream", False):
                raise ValueError("generate_image does not support streaming")
            supported = {
                "area",
                "disable_prompt_enhanced",
                "output_compression",
                "output_format",
            }
            unsupported = kwargs.keys() - supported
            if unsupported:
                raise ValueError(
                    f"Unsupported MiniMax H3 image options: {', '.join(sorted(unsupported))}"
                )
            if size != "auto" and (
                aspect_ratio is not None or kwargs.get("area") is not None
            ):
                raise ValueError("Set size='auto' when using aspect_ratio or area")
            body.update(kwargs)
            body["size"] = size
            if aspect_ratio is not None:
                body["aspect_ratio"] = aspect_ratio
            if n is not None:
                body["n"] = n
            if normalized_format == "base64":
                body["response_format"] = "b64_json"
            return await self._generate_h3_images(api_key, body)

        optional_fields = {
            "subject_reference": subject_reference,
            "aspect_ratio": aspect_ratio,
            "width": width,
            "height": height,
            "seed": seed,
            "n": n,
            "prompt_optimizer": prompt_optimizer,
        }
        body.update(
            {key: value for key, value in optional_fields.items() if value is not None}
        )

        if aspect_ratio is None and width is None and height is None and size:
            size_match = re.fullmatch(r"\s*(\d+)\s*[xX]\s*(\d+)\s*", size)
            if size_match:
                body["width"] = int(size_match.group(1))
                body["height"] = int(size_match.group(2))

        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }
        timeout = aiohttp.ClientTimeout(total=120.0)
        async with aiohttp.ClientSession(timeout=timeout) as session:
            async with session.post(
                f"{self._base_url}/image_generation",
                headers=headers,
                json=body,
            ) as response:
                if response.status >= 400:
                    detail = await response.text()
                    raise RuntimeError(
                        f"MiniMax image generation failed ({response.status}): "
                        f"{detail[:500]}"
                    )
                data = await response.json()

        if not isinstance(data, dict):
            raise RuntimeError("MiniMax image generation returned an invalid response")
        base_resp = data.get("base_resp") or {}
        if not isinstance(base_resp, dict):
            raise RuntimeError("MiniMax image generation returned an invalid response")
        status_code = base_resp.get("status_code")
        if status_code not in (None, 0):
            status_msg = base_resp.get("status_msg") or "unknown error"
            raise RuntimeError(
                f"MiniMax image generation failed ({status_code}): {status_msg}"
            )

        response_data = data.get("data") or {}
        if not isinstance(response_data, dict):
            raise RuntimeError("MiniMax image generation returned an invalid response")
        response_key = "image_base64" if normalized_format == "base64" else "image_urls"
        image_values = response_data.get(response_key)
        if not isinstance(image_values, list):
            raise RuntimeError(f"MiniMax image generation returned no {response_key}")

        images: List[ImageOutput] = []
        for value in image_values:
            if not isinstance(value, str) or not value:
                continue
            if normalized_format == "base64":
                encoded = value.split(",", 1)[1] if value.startswith("data:") else value
                images.append(ImageOutput(b64_json=encoded))
            else:
                images.append(ImageOutput(url=value))
        if not images:
            raise RuntimeError("MiniMax image generation returned no images")

        return MultimodalResponse(
            text=prompt,
            audio=None,
            images=images,
            files=[],
            raw_response=data,
        )

    async def _generate_h3_images(
        self, api_key: str, body: dict[str, Any]
    ) -> MultimodalResponse:
        import asyncio

        import aiohttp

        # The endpoint is not idempotent: the server charges for images it
        # generated even when the client never reads the response, and a retry
        # generates (and charges) again.
        may_have_billed = (
            " The request may still have completed and incurred a charge; "
            "do not retry automatically."
        )
        base_url = self._base_url
        if base_url == MINIMAX_CN_BASE_URL:
            base_url = "https://api.minimax.cn/v1"
        async with aiohttp.ClientSession(
            timeout=aiohttp.ClientTimeout(total=600)
        ) as session:
            try:
                async with session.post(
                    f"{base_url}/images/generations",
                    headers={"Authorization": f"Bearer {api_key}"},
                    json=body,
                    allow_redirects=False,
                ) as response:
                    status = response.status
                    try:
                        data = await response.json()
                    except (aiohttp.ContentTypeError, ValueError) as exc:
                        raise RuntimeError(
                            f"MiniMax H3 image generation returned invalid JSON (HTTP {status})."
                            + may_have_billed
                        ) from exc
            except (
                # asyncio.TimeoutError is a distinct class from the builtin on
                # Python 3.10; socket-level timeouts surface as the builtin.
                asyncio.TimeoutError,
                TimeoutError,
                aiohttp.ClientConnectionError,
                aiohttp.ClientPayloadError,
                aiohttp.ClientResponseError,
            ) as exc:
                raise RuntimeError(
                    "MiniMax H3 image generation was interrupted. The request may still complete and incur a charge."
                ) from exc

        error = data.get("error") if isinstance(data, dict) else None
        if status != 200 or error:
            detail = error.get("message") if isinstance(error, dict) else None
            if not detail and isinstance(data, dict):
                # All-failed responses document per-image errors in ``data``
                # and do not promise a top-level ``error``.
                for item in data.get("data") or []:
                    item_error = item.get("error") if isinstance(item, dict) else None
                    if isinstance(item_error, dict) and item_error.get("message"):
                        detail = str(item_error["message"])
                        break
            raise RuntimeError(
                f"MiniMax H3 image generation failed (HTTP {status}): {detail or 'unknown error'}"
            )

        items = data.get("data") if isinstance(data, dict) else None
        if not isinstance(items, list) or not items:
            raise RuntimeError(
                "MiniMax H3 image generation returned an invalid image list."
                + may_have_billed
            )
        field = body["response_format"]
        images = [
            ImageOutput(
                **{field: item[field]},
                revised_prompt=(
                    item["revised_prompt"]
                    if isinstance(item.get("revised_prompt"), str)
                    else None
                ),
            )
            for item in items
            if isinstance(item, dict)
            and not item.get("error")
            and isinstance(item.get(field), str)
            and item[field]
        ]
        if not images:
            raise RuntimeError(
                "MiniMax H3 image generation returned no images." + may_have_billed
            )
        return MultimodalResponse(text=body["prompt"], images=images, raw_response=data)

    async def generate_audio(
        self,
        text: str,
        model: Optional[str] = None,
        voice: str = "alloy",
        format: str = "wav",
        *,
        system: Optional[str] = None,
        stream: bool = False,
        language_boost: Optional[str] = None,
        output_format: str = "hex",
        voice_setting: Optional[Dict[str, Any]] = None,
        pronunciation_dict: Optional[Dict[str, Any]] = None,
        audio_setting: Optional[Dict[str, Any]] = None,
        voice_modify: Optional[Dict[str, Any]] = None,
        subtitle_enable: Optional[bool] = None,
        **kwargs,
    ) -> MultimodalResponse:
        """Generate speech via the MiniMax t2a_v2 endpoint."""
        import base64
        import os

        import aiohttp

        api_key = self._api_key or os.environ.get("MINIMAX_API_KEY")
        if not api_key:
            raise ValueError(
                "MiniMax API key required. Set MINIMAX_API_KEY or pass api_key "
                "to MiniMaxProvider."
            )
        if stream:
            raise ValueError("MiniMax streaming TTS is not supported by generate_audio")
        if output_format not in {"hex", "url"}:
            raise ValueError("MiniMax audio output_format must be hex or url")

        audio_options = dict(audio_setting or {})
        audio_format = audio_options.get("format", format)
        if audio_format not in {"mp3", "wav", "flac", "pcm"}:
            raise ValueError("MiniMax audio format must be mp3, wav, flac, or pcm")
        audio_options["format"] = audio_format

        voice_options = dict(voice_setting or {})
        speed = kwargs.pop("speed", None)
        if voice != "alloy":
            voice_options.setdefault("voice_id", voice)
        if speed is not None and voice_options:
            voice_options.setdefault("speed", speed)
        elif speed not in (None, 1.0):
            raise ValueError(
                "MiniMax speed requires a voice or voice_setting with voice_id"
            )
        if voice_options and not voice_options.get("voice_id"):
            raise ValueError("MiniMax voice_setting requires voice_id")

        send_model = self._strip_prefix(model or "speech-2.8-hd")
        if not send_model:
            raise ValueError("MiniMax audio generation requires a model")

        body: Dict[str, Any] = {
            "model": send_model,
            "text": text,
            "stream": False,
            "output_format": output_format,
            "audio_setting": audio_options,
        }
        optional_fields = {
            "language_boost": language_boost,
            "voice_setting": voice_options or None,
            "pronunciation_dict": pronunciation_dict,
            "voice_modify": voice_modify,
            "subtitle_enable": subtitle_enable,
        }
        body.update(
            {key: value for key, value in optional_fields.items() if value is not None}
        )

        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }
        timeout = aiohttp.ClientTimeout(total=120.0)
        async with aiohttp.ClientSession(timeout=timeout) as session:
            async with session.post(
                f"{self._base_url}/t2a_v2",
                headers=headers,
                json=body,
            ) as response:
                if response.status >= 400:
                    detail = await response.text()
                    raise RuntimeError(
                        f"MiniMax audio generation failed ({response.status}): "
                        f"{detail[:500]}"
                    )
                data = await response.json()

        if not isinstance(data, dict):
            raise RuntimeError("MiniMax audio generation returned an invalid response")
        base_resp = data.get("base_resp") or {}
        if not isinstance(base_resp, dict):
            raise RuntimeError("MiniMax audio generation returned an invalid response")
        status_code = base_resp.get("status_code")
        if status_code not in (None, 0):
            status_msg = base_resp.get("status_msg") or "unknown error"
            raise RuntimeError(
                f"MiniMax audio generation failed ({status_code}): {status_msg}"
            )

        response_data = data.get("data") or {}
        if not isinstance(response_data, dict):
            raise RuntimeError("MiniMax audio generation returned no audio")
        status = response_data.get("status")
        if status not in (None, 2):
            raise RuntimeError("MiniMax audio generation did not complete")
        audio_value = response_data.get("audio")
        if not isinstance(audio_value, str) or not audio_value:
            raise RuntimeError("MiniMax audio generation returned no audio")

        if output_format == "url":
            output = AudioOutput(data=None, format=audio_format, url=audio_value)
        else:
            try:
                audio_bytes = bytes.fromhex(audio_value)
            except ValueError as exc:
                raise RuntimeError(
                    "MiniMax audio generation returned invalid hex audio"
                ) from exc
            output = AudioOutput(
                data=base64.b64encode(audio_bytes).decode("ascii"),
                format=audio_format,
                url=None,
            )
        return MultimodalResponse(
            text=text,
            audio=output,
            images=[],
            files=[],
            raw_response=data,
        )

    async def clone_voice(
        self,
        audio: Union[str, Path, bytes],
        voice_id: Optional[str] = None,
        model: Optional[str] = None,
        purpose: str = "voice_clone",
        filename: Optional[str] = None,
        content_type: Optional[str] = None,
        **kwargs,
    ) -> MultimodalResponse:
        """
        Clone a voice from a reference audio sample via the MiniMax voice_clone
        endpoint.

        The reference audio is uploaded to the MiniMax file store and then used
        to create a new voice that can be referenced by ``voice_id`` in later
        speech calls.

        Args:
            audio: Reference audio sample, as a file path or raw bytes.
            voice_id: ID to assign to the newly cloned voice.
            model: MiniMax speech model used for the clone (defaults to
                ``speech-2.8-hd``). A ``minimax/`` prefix is stripped.
            purpose: File upload purpose; ``voice_clone`` or ``prompt_audio``.
            filename: Name for the uploaded reference audio (inferred from a
                file path when not provided).
            content_type: MIME type for the uploaded audio (inferred from the
                file extension when not provided).
            **kwargs: Reserved for future use.

        Returns:
            MultimodalResponse whose ``text`` carries the cloned ``voice_id``
            and whose ``raw_response`` contains the upload and clone responses.

        Raises:
            ValueError: If the API key, voice ID, model, audio data, or purpose
                is invalid.
            RuntimeError: If either the upload or the clone request fails.
        """
        import mimetypes
        import os

        import aiohttp

        api_key = self._api_key or os.environ.get("MINIMAX_API_KEY")
        if not api_key:
            raise ValueError(
                "MiniMax API key required. Set MINIMAX_API_KEY or pass api_key "
                "to MiniMaxProvider."
            )
        if not voice_id:
            raise ValueError("MiniMax voice cloning requires a voice_id")
        if purpose not in {"voice_clone", "prompt_audio"}:
            raise ValueError(
                "MiniMax voice cloning purpose must be voice_clone or prompt_audio"
            )
        send_model = self._strip_prefix(model or "speech-2.8-hd")
        if not send_model:
            raise ValueError("MiniMax voice cloning requires a model")

        if isinstance(audio, (str, Path)):
            audio_path = Path(audio)
            audio_data = audio_path.read_bytes()
            inferred_name = audio_path.name or None
        elif isinstance(audio, bytes):
            audio_data = audio
            inferred_name = None
        else:
            raise ValueError("MiniMax voice cloning audio must be a file path or bytes")
        upload_name = filename or inferred_name
        if not upload_name:
            raise ValueError(
                "MiniMax voice cloning requires a filename for raw audio bytes"
            )
        upload_type = (
            content_type or mimetypes.guess_type(upload_name)[0] or "audio/mpeg"
        )

        headers = {"Authorization": f"Bearer {api_key}"}
        timeout = aiohttp.ClientTimeout(total=120.0)
        async with aiohttp.ClientSession(timeout=timeout) as session:
            upload_form = aiohttp.FormData()
            upload_form.add_field(
                "file",
                audio_data,
                filename=upload_name,
                content_type=upload_type,
            )
            upload_form.add_field("purpose", purpose)
            async with session.post(
                f"{self._base_url}/files/upload",
                headers=headers,
                data=upload_form,
            ) as response:
                upload_data = await self._read_response(
                    response, "file upload", service="voice cloning"
                )
            file_id = self._extract_file_id(upload_data)
            if not file_id:
                raise RuntimeError("MiniMax voice cloning upload returned no file_id")

            clone_form = aiohttp.FormData()
            clone_form.add_field("file_id", file_id)
            clone_form.add_field("voice_id", voice_id)
            clone_form.add_field("model", send_model)
            async with session.post(
                f"{self._base_url}/voice_clone",
                headers=headers,
                data=clone_form,
            ) as response:
                clone_data = await self._read_response(
                    response, "clone", service="voice cloning"
                )
            cloned_voice_id = str(clone_data.get("voice_id") or "")
            if not cloned_voice_id:
                raise RuntimeError("MiniMax voice cloning returned no voice_id")

        return MultimodalResponse(
            text=cloned_voice_id,
            audio=None,
            images=[],
            files=[],
            raw_response={"upload": upload_data, "clone": clone_data},
        )

    async def generate_music(
        self,
        prompt: str,
        model: Optional[str] = None,
        duration: Optional[int] = None,
        **kwargs,
    ) -> MultimodalResponse:
        """Generate music via the MiniMax music_generation endpoint."""
        import base64
        import os

        import aiohttp

        api_key = self._api_key or os.environ.get("MINIMAX_API_KEY")
        if not api_key:
            raise ValueError(
                "MiniMax API key required. Set MINIMAX_API_KEY or pass api_key "
                "to MiniMaxProvider."
            )
        body = {
            "model": model or "music-3.0",
            "prompt": prompt,
            "output_format": kwargs.pop("output_format", "url"),
            "stream": kwargs.pop("stream", False),
        }
        if duration is not None:
            body["audio_setting"] = {
                "sample_rate": kwargs.pop("sample_rate", 44100),
                "bitrate": kwargs.pop("bitrate", 256000),
                "format": kwargs.pop("format", "mp3"),
                "duration": duration,
            }
        body.update(
            {
                k: v
                for k, v in kwargs.items()
                if k
                in {
                    "lyrics",
                    "lyrics_optimizer",
                    "is_instrumental",
                    "audio_setting",
                    "aigc_watermark",
                    "cover_feature_id",
                }
            }
        )
        async with aiohttp.ClientSession() as session:
            async with session.post(
                f"{self._base_url}/music_generation",
                json=body,
                headers={
                    "Authorization": f"Bearer {api_key}",
                    "Content-Type": "application/json",
                },
            ) as response:
                data = await response.json()
                if (
                    response.status >= 400
                    or data.get("base_resp", {}).get("status_code") != 0
                ):
                    raise RuntimeError(
                        f"MiniMax music generation failed ({response.status}): {data}"
                    )
        audio = data.get("data", {}).get("audio")
        audio_data = (
            base64.b64encode(bytes.fromhex(audio)).decode("ascii")
            if audio and body["output_format"] == "hex"
            else None
        )
        output = AudioOutput(
            data=audio_data,
            format=body.get("audio_setting", {}).get("format", "mp3"),
            url=audio if body["output_format"] == "url" else None,
        )
        return MultimodalResponse(
            text=prompt, audio=output, images=[], files=[], raw_response=data
        )

    @staticmethod
    def _strip_prefix(model: str) -> str:
        return model[len("minimax/") :] if model.startswith("minimax/") else model

    @staticmethod
    def _check_api_response(
        payload: Dict[str, Any], operation: str, service: str = "video"
    ) -> None:
        base_resp = payload.get("base_resp") or {}
        status_code = base_resp.get("status_code")
        if status_code not in (None, 0):
            status_msg = base_resp.get("status_msg") or "unknown error"
            raise RuntimeError(
                f"MiniMax {service} {operation} failed ({status_code}): {status_msg}"
            )

    async def _read_response(
        self, response: Any, operation: str, service: str = "video"
    ) -> Dict[str, Any]:
        if response.status >= 400:
            detail = await response.text()
            raise RuntimeError(
                f"MiniMax {service} {operation} failed ({response.status}): "
                f"{detail[:500]}"
            )
        payload = await response.json()
        if not isinstance(payload, dict):
            raise RuntimeError(
                f"MiniMax {service} {operation} returned an invalid response"
            )
        self._check_api_response(payload, operation, service=service)
        return payload

    @staticmethod
    def _extract_file_id(payload: Dict[str, Any]) -> str:
        """Extract the uploaded file id from a MiniMax file upload response."""
        file_info = payload.get("file")
        if isinstance(file_info, dict):
            file_id = str(file_info.get("file_id") or "")
            if file_id:
                return file_id
        data = payload.get("data")
        if isinstance(data, dict):
            file_id = str(data.get("file_id") or "")
            if file_id:
                return file_id
        return str(payload.get("file_id") or "")

    def _require_api_key(self) -> str:
        import os

        api_key = self._api_key or os.environ.get("MINIMAX_API_KEY")
        if not api_key:
            raise ValueError(
                "MiniMax API key required. Set MINIMAX_API_KEY or pass api_key "
                "to MiniMaxProvider."
            )
        return api_key

    def _base_url_for_version(self, version: str) -> str:
        if re.search(r"/v\d+$", self._base_url):
            return re.sub(r"/v\d+$", f"/{version}", self._base_url)
        return f"{self._base_url}/{version}"

    def _uses_cn_endpoint(self) -> bool:
        return urlparse(self._base_url).hostname == "api.minimaxi.com"

    @staticmethod
    def _video_client_timeout() -> Any:
        import aiohttp

        return aiohttp.ClientTimeout(total=None, connect=30.0, sock_read=120.0)

    @staticmethod
    def _normalize_task_id(task_id: str) -> str:
        normalized = str(task_id or "").strip()
        if not normalized:
            raise ValueError("MiniMax video task_id is required")
        return normalized

    @classmethod
    def _validate_h3_content(cls, content: List[Dict[str, Any]]) -> Dict[str, bool]:
        if not isinstance(content, list) or not content:
            raise ValueError("MiniMax-H3 video content must be a non-empty list")

        text_count = 0
        unroled_images = 0
        role_counts = {role: 0 for role in cls.H3_CONTENT_ROLES}
        allowed_roles = {
            "image_url": {None, "first_frame", "last_frame", "reference_image"},
            "video_url": {"reference_video"},
            "audio_url": {"reference_audio"},
        }

        for item in content:
            if not isinstance(item, dict):
                raise ValueError("MiniMax-H3 content entries must be objects")
            content_type = item.get("type")
            if content_type not in cls.H3_CONTENT_TYPES:
                raise ValueError(
                    "MiniMax-H3 content type must be text, image_url, video_url, "
                    "or audio_url"
                )

            role = item.get("role")
            if role is not None and role not in cls.H3_CONTENT_ROLES:
                raise ValueError(f"Unsupported MiniMax-H3 content role: {role}")

            if content_type == "text":
                text = item.get("text")
                if not isinstance(text, str) or not text.strip():
                    raise ValueError("MiniMax-H3 content requires non-empty text")
                if len(text) > 7000:
                    raise ValueError(
                        "MiniMax-H3 text content cannot exceed 7000 characters"
                    )
                if role is not None:
                    raise ValueError("MiniMax-H3 text content cannot define a role")
                text_count += 1
                continue

            media = item.get(content_type)
            if not isinstance(media, dict) or not isinstance(media.get("url"), str):
                raise ValueError(
                    f"MiniMax-H3 {content_type} content requires a nested url"
                )
            if not media["url"].strip():
                raise ValueError(f"MiniMax-H3 {content_type} url cannot be empty")
            if role not in allowed_roles[content_type]:
                raise ValueError(
                    f"MiniMax-H3 {content_type} content does not support role {role}"
                )
            if role is None:
                unroled_images += 1
            else:
                role_counts[role] += 1

        if text_count == 0:
            raise ValueError("MiniMax-H3 video content requires a text entry")
        if unroled_images + role_counts["first_frame"] > 1:
            raise ValueError("MiniMax-H3 content supports at most one first frame")
        if role_counts["last_frame"] > 1:
            raise ValueError("MiniMax-H3 content supports at most one last frame")
        if role_counts["reference_image"] > 9:
            raise ValueError(
                "MiniMax-H3 content supports at most nine reference images"
            )
        if role_counts["reference_video"] > 3:
            raise ValueError(
                "MiniMax-H3 content supports at most three reference videos"
            )
        if role_counts["reference_audio"] > 3:
            raise ValueError(
                "MiniMax-H3 content supports at most three reference audio clips"
            )

        has_frames = bool(
            unroled_images or role_counts["first_frame"] or role_counts["last_frame"]
        )
        has_references = bool(
            role_counts["reference_image"]
            or role_counts["reference_video"]
            or role_counts["reference_audio"]
        )
        if has_frames and has_references:
            raise ValueError(
                "MiniMax-H3 frame inputs and reference inputs are mutually exclusive"
            )
        if role_counts["last_frame"] and not (
            unroled_images or role_counts["first_frame"]
        ):
            raise ValueError("MiniMax-H3 last_frame requires a first_frame")
        if role_counts["reference_audio"] and not (
            role_counts["reference_image"] or role_counts["reference_video"]
        ):
            raise ValueError(
                "MiniMax-H3 reference_audio requires a reference image or video"
            )

        return {
            "text_only": not has_frames and not has_references,
            "has_frames": has_frames,
            "has_references": has_references,
        }

    def _build_h3_request(
        self,
        *,
        content: List[Dict[str, Any]],
        duration: float,
        model: str = MINIMAX_H3_MODEL,
        resolution: str = "2K",
        ratio: Optional[str] = None,
        callback_url: Optional[str] = None,
        aigc_watermark: Optional[bool] = None,
    ) -> Dict[str, Any]:
        send_model = self._strip_prefix(model)
        if send_model != MINIMAX_H3_MODEL:
            raise ValueError(f"MiniMax v2 video generation requires {MINIMAX_H3_MODEL}")
        if isinstance(duration, bool) or not float(duration).is_integer():
            raise ValueError("MiniMax-H3 video duration must be a whole number")
        normalized_duration = int(duration)
        if not 4 <= normalized_duration <= 15:
            raise ValueError(
                "MiniMax-H3 video duration must be between 4 and 15 seconds"
            )
        normalized_resolution = str(resolution).upper()
        if normalized_resolution not in {"768P", "2K"}:
            raise ValueError("MiniMax-H3 video resolution must be 768P or 2K")

        content_info = self._validate_h3_content(content)
        if ratio is not None and ratio not in self.H3_RATIOS:
            raise ValueError(f"Unsupported MiniMax-H3 video ratio: {ratio}")
        if content_info["text_only"]:
            if ratio is None or ratio == "adaptive":
                raise ValueError(
                    "MiniMax-H3 text-to-video requires a non-adaptive ratio"
                )
            normalized_ratio = ratio
        elif content_info["has_frames"]:
            normalized_ratio = "adaptive"
        else:
            normalized_ratio = ratio or "adaptive"

        body: Dict[str, Any] = {
            "model": send_model,
            "content": content,
            "resolution": normalized_resolution,
            "duration": normalized_duration,
            "ratio": normalized_ratio,
        }
        if callback_url is not None:
            if not callback_url.strip():
                raise ValueError("MiniMax-H3 callback_url cannot be empty")
            body["callback_url"] = callback_url
        if aigc_watermark is not None:
            if not self._uses_cn_endpoint():
                raise ValueError(
                    "aigc_watermark is only supported by the China endpoint"
                )
            body["aigc_watermark"] = aigc_watermark

        body_size = len(
            json.dumps(body, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        )
        if body_size > self.H3_MAX_REQUEST_BODY_BYTES:
            raise ValueError("MiniMax-H3 request body cannot exceed 64 MB")
        return body

    async def _request_v2(
        self,
        session: Any,
        method: str,
        path: str,
        operation: str,
        *,
        json_body: Optional[Dict[str, Any]] = None,
        params: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        api_key = self._require_api_key()
        request = getattr(session, method)
        kwargs: Dict[str, Any] = {
            "headers": {
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            }
        }
        if json_body is not None:
            kwargs["json"] = json_body
        if params:
            kwargs["params"] = params
        url = f"{self._base_url_for_version('v2')}{path}"
        async with request(url, **kwargs) as response:
            return await self._read_response(response, operation)

    async def create_video_task(
        self,
        *,
        content: List[Dict[str, Any]],
        duration: float,
        model: str = MINIMAX_H3_MODEL,
        resolution: str = "2K",
        ratio: Optional[str] = None,
        callback_url: Optional[str] = None,
        aigc_watermark: Optional[bool] = None,
    ) -> Dict[str, Any]:
        """Create a MiniMax-H3 v2 video generation task."""
        import aiohttp

        body = self._build_h3_request(
            content=content,
            duration=duration,
            model=model,
            resolution=resolution,
            ratio=ratio,
            callback_url=callback_url,
            aigc_watermark=aigc_watermark,
        )
        async with aiohttp.ClientSession(
            timeout=self._video_client_timeout()
        ) as session:
            return await self._request_v2(
                session,
                "post",
                "/video_generation",
                "create",
                json_body=body,
            )

    async def query_video_task(self, task_id: str) -> Dict[str, Any]:
        """Query a MiniMax-H3 v2 video generation task."""
        import aiohttp

        normalized_task_id = quote(self._normalize_task_id(task_id), safe="")
        async with aiohttp.ClientSession(
            timeout=self._video_client_timeout()
        ) as session:
            return await self._request_v2(
                session,
                "get",
                f"/query/video_generation/{normalized_task_id}",
                "query",
            )

    async def list_video_tasks(
        self,
        *,
        page_num: Optional[int] = None,
        page_size: Optional[int] = None,
        status: Optional[str] = None,
        task_ids: Optional[List[str]] = None,
        model: Optional[str] = None,
        task_type: Optional[str] = None,
    ) -> Dict[str, Any]:
        """List MiniMax-H3 v2 video generation tasks."""
        import aiohttp

        params: Dict[str, Any] = {}
        if page_num is not None:
            if page_num < 1:
                raise ValueError("page_num must be at least 1")
            params["page_num"] = page_num
        if page_size is not None:
            if page_size < 1:
                raise ValueError("page_size must be at least 1")
            params["page_size"] = page_size
        if status is not None:
            if status not in self.H3_TASK_STATUSES:
                raise ValueError(f"Unsupported MiniMax-H3 task status: {status}")
            params["filter.status"] = status
        if task_ids:
            params["filter.task_ids"] = task_ids
        if model is not None:
            params["filter.model"] = self._strip_prefix(model)
        if task_type is not None:
            if task_type not in self.H3_TASK_TYPES:
                raise ValueError(f"Unsupported MiniMax-H3 task type: {task_type}")
            params["filter.task_type"] = task_type

        async with aiohttp.ClientSession(
            timeout=self._video_client_timeout()
        ) as session:
            return await self._request_v2(
                session,
                "get",
                "/query/video_generation",
                "list",
                params=params,
            )

    async def delete_video_task(self, task_id: str) -> Dict[str, Any]:
        """Cancel or delete a MiniMax-H3 v2 video generation task."""
        import aiohttp

        normalized_task_id = quote(self._normalize_task_id(task_id), safe="")
        async with aiohttp.ClientSession(
            timeout=self._video_client_timeout()
        ) as session:
            return await self._request_v2(
                session,
                "delete",
                f"/video_generation/{normalized_task_id}",
                "delete",
            )

    def _estimate_h3_cost_usd(
        self, usage: Dict[str, Any], resolution: str
    ) -> Optional[float]:
        if urlparse(self._base_url).hostname != "api.minimax.io":
            return None
        pricing = MINIMAX_H3_VIDEO_METADATA["pricing"]["global_en"]
        output_seconds = float(usage.get("output_seconds") or 0)
        input_seconds = float(usage.get("input_seconds") or 0)
        image_count = int(
            usage.get("input_image_count") or usage.get("image_count") or 0
        )
        normalized_resolution = str(resolution).upper()
        output_cost = (
            output_seconds * pricing["output_video"]["rates"][normalized_resolution]
        )
        input_video_cost = (
            input_seconds
            * pricing["input_reference_video"]["rates"][normalized_resolution]
        )
        image_cost = (
            max(image_count - pricing["input_reference_images"]["free_count"], 0)
            * pricing["input_reference_images"]["additional_image"]
        )
        return round(output_cost + input_video_cost + image_cost, 6)

    async def _generate_h3_video(
        self,
        *,
        prompt: str,
        content: Optional[List[Dict[str, Any]]],
        image_url: Optional[str],
        duration: Optional[float],
        resolution: Optional[str],
        ratio: Optional[str],
        callback_url: Optional[str],
        aigc_watermark: Optional[bool],
        extra: Optional[Dict[str, Any]],
        poll_interval: float,
        timeout: float,
        kwargs: Dict[str, Any],
    ) -> MultimodalResponse:
        import asyncio
        import time

        import aiohttp

        if duration is None:
            raise ValueError("MiniMax-H3 video generation requires duration")
        unsupported = set((extra or {})) | set(kwargs)
        if unsupported:
            raise ValueError(
                f"Unsupported MiniMax-H3 video request fields: {sorted(unsupported)}"
            )

        content_items = [dict(item) for item in (content or [])]
        if not any(item.get("type") == "text" for item in content_items):
            content_items.insert(0, {"type": "text", "text": prompt})
        if image_url:
            content_items.append(
                {
                    "type": "image_url",
                    "image_url": {"url": image_url},
                    "role": "first_frame",
                }
            )

        body = self._build_h3_request(
            content=content_items,
            duration=duration,
            resolution=resolution or "2K",
            ratio=ratio,
            callback_url=callback_url,
            aigc_watermark=aigc_watermark,
        )
        client_timeout = self._video_client_timeout()
        async with aiohttp.ClientSession(timeout=client_timeout) as session:
            submit_data = await self._request_v2(
                session,
                "post",
                "/video_generation",
                "create",
                json_body=body,
            )
            task_id = str(submit_data.get("task_id") or "")
            if not task_id:
                raise RuntimeError("MiniMax-H3 video create returned no task_id")

            encoded_task_id = quote(task_id, safe="")
            start_time = time.monotonic()
            query_data: Dict[str, Any] = {}
            task: Dict[str, Any] = {}
            while True:
                elapsed = time.monotonic() - start_time
                if elapsed >= timeout:
                    raise TimeoutError(
                        f"MiniMax-H3 video generation timed out after {timeout}s "
                        f"(task {task_id})"
                    )
                await asyncio.sleep(min(poll_interval, timeout - elapsed))
                query_data = await self._request_v2(
                    session,
                    "get",
                    f"/query/video_generation/{encoded_task_id}",
                    "query",
                )
                task = query_data.get("task") or {}
                status = str(task.get("status") or "").lower()
                if status == "succeeded":
                    break
                if status in {"failed", "cancelled", "expired"}:
                    error = task.get("error") or {}
                    detail = error.get("message") or status
                    raise RuntimeError(f"MiniMax-H3 video generation failed: {detail}")

        video_url = (task.get("content") or {}).get("url")
        if not video_url:
            raise RuntimeError("MiniMax-H3 video task succeeded without a content URL")
        _assert_safe_download_url(video_url)

        task_duration = task.get("duration") or body["duration"]
        task_resolution = task.get("resolution") or body["resolution"]
        task_ratio = task.get("ratio") or body["ratio"]
        usage = task.get("usage") or {}
        cost_usd = self._estimate_h3_cost_usd(usage, task_resolution)
        filename = "generated_video.mp4"
        file_output = FileOutput(
            url=video_url,
            data=None,
            mime_type="video/mp4",
            filename=filename,
        )
        video_output = VideoOutput(
            url=video_url,
            data=None,
            mime_type="video/mp4",
            filename=filename,
            duration=task_duration,
            resolution=task_resolution,
            aspect_ratio=task_ratio,
            has_audio=True,
            cost_usd=cost_usd,
        )
        return MultimodalResponse(
            text=prompt,
            audio=None,
            images=[],
            files=[file_output],
            videos=[video_output],
            raw_response={"submit": submit_data, "query": query_data},
            cost_usd=cost_usd,
            usage=usage,
            cost_source="minimax_h3_metadata" if cost_usd is not None else None,
        )

    async def generate_video(
        self,
        prompt: str,
        model: Optional[str] = None,
        image_url: Optional[str] = None,
        duration: Optional[float] = None,
        resolution: Optional[str] = None,
        content: Optional[List[Dict[str, Any]]] = None,
        ratio: Optional[str] = None,
        callback_url: Optional[str] = None,
        aigc_watermark: Optional[bool] = None,
        extra: Optional[Dict[str, Any]] = None,
        poll_interval: float = 10.0,
        timeout: float = 600.0,
        **kwargs,
    ) -> MultimodalResponse:
        """Submit, poll, and retrieve a MiniMax video generation task."""
        import asyncio
        import os
        import time

        import aiohttp

        api_key = self._api_key or os.environ.get("MINIMAX_API_KEY")
        if not api_key:
            raise ValueError(
                "MiniMax API key required. Set MINIMAX_API_KEY or pass api_key "
                "to MiniMaxProvider."
            )
        if poll_interval < 0:
            raise ValueError("poll_interval must be non-negative")
        if timeout <= 0:
            raise ValueError("timeout must be greater than zero")

        send_model = self._strip_prefix(model or MINIMAX_H3_MODEL)
        if not send_model:
            raise ValueError("MiniMax video generation requires an explicit model")
        if send_model == MINIMAX_H3_MODEL:
            return await self._generate_h3_video(
                prompt=prompt,
                content=content,
                image_url=image_url,
                duration=duration,
                resolution=resolution,
                ratio=ratio,
                callback_url=callback_url,
                aigc_watermark=aigc_watermark,
                extra=extra,
                poll_interval=poll_interval,
                timeout=timeout,
                kwargs=kwargs,
            )
        if content is not None:
            raise ValueError(
                "MiniMax v2 structured content requires the MiniMax-H3 model"
            )

        body: Dict[str, Any] = {"model": send_model, "prompt": prompt}
        if image_url:
            body["first_frame_image"] = image_url
        if duration is not None:
            if not float(duration).is_integer():
                raise ValueError("MiniMax video duration must be a whole number")
            body["duration"] = int(duration)
        if resolution:
            body["resolution"] = resolution.upper()
        # Unlike the H3 path, these are forwarded unvalidated: the v1 API
        # accepts them directly and pre-H3 releases passed them through
        # **kwargs verbatim.
        if ratio is not None:
            body["ratio"] = ratio
        if callback_url is not None:
            body["callback_url"] = callback_url
        if aigc_watermark is not None:
            body["aigc_watermark"] = aigc_watermark
        overrides = {**(extra or {}), **kwargs}
        # Validated/normalized above — merging them from extra/kwargs would
        # bypass those checks (e.g. a fractional duration or lowercase
        # resolution).
        reserved = {
            "model",
            "prompt",
            "first_frame_image",
            "duration",
            "resolution",
        } & overrides.keys()
        if reserved:
            raise ValueError(
                "extra/kwargs may not override validated request fields: "
                f"{sorted(reserved)}"
            )
        if overrides:
            body.update(overrides)

        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }
        submit_url = f"{self._base_url}/video_generation"
        query_url = f"{self._base_url}/query/video_generation"
        retrieve_url = f"{self._base_url}/files/retrieve"
        client_timeout = aiohttp.ClientTimeout(
            total=None,
            connect=30.0,
            sock_read=120.0,
        )

        async with aiohttp.ClientSession(timeout=client_timeout) as session:
            async with session.post(submit_url, headers=headers, json=body) as response:
                submit_data = await self._read_response(response, "submit")

            task_id = str(submit_data.get("task_id") or "")
            if not task_id:
                raise RuntimeError("MiniMax video submit returned no task_id")

            start_time = time.monotonic()
            query_data: Dict[str, Any] = {}
            while True:
                elapsed = time.monotonic() - start_time
                if elapsed >= timeout:
                    raise TimeoutError(
                        f"MiniMax video generation timed out after {timeout}s "
                        f"(task {task_id})"
                    )
                await asyncio.sleep(min(poll_interval, timeout - elapsed))

                async with session.get(
                    query_url,
                    headers=headers,
                    params={"task_id": task_id},
                ) as response:
                    query_data = await self._read_response(response, "query")

                status = str(query_data.get("status") or "").lower()
                if status == "success":
                    break
                if status in {"fail", "failed"}:
                    detail = (
                        query_data.get("error_message")
                        or (query_data.get("base_resp") or {}).get("status_msg")
                        or "unknown error"
                    )
                    raise RuntimeError(f"MiniMax video generation failed: {detail}")

            file_id = str(query_data.get("file_id") or "")
            if not file_id:
                raise RuntimeError("MiniMax video task succeeded without a file_id")

            async with session.get(
                retrieve_url,
                headers=headers,
                params={"file_id": file_id},
            ) as response:
                file_data = await self._read_response(response, "file retrieval")

        file_info = file_data.get("file") or {}
        video_url = file_info.get("download_url")
        if not video_url:
            raise RuntimeError("MiniMax file retrieval returned no download_url")
        _assert_safe_download_url(video_url)

        filename = file_info.get("filename") or "generated_video.mp4"
        normalized_resolution = resolution.upper() if resolution else None
        file_output = FileOutput(
            url=video_url,
            data=None,
            mime_type="video/mp4",
            filename=filename,
        )
        video_output = VideoOutput(
            url=video_url,
            data=None,
            mime_type="video/mp4",
            filename=filename,
            duration=duration,
            resolution=normalized_resolution,
        )
        return MultimodalResponse(
            text=prompt,
            audio=None,
            images=[],
            files=[file_output],
            videos=[video_output],
            raw_response={
                "submit": submit_data,
                "query": query_data,
                "file": file_data,
            },
        )


class LiteLLMProvider(MediaProvider):
    """
    LiteLLM-based provider for OpenAI, Azure, and other LiteLLM-supported backends.

    Uses LiteLLM's image_generation and speech APIs.

    Image Models:
    - dall-e-3 - OpenAI DALL-E 3
    - dall-e-2 - OpenAI DALL-E 2
    - azure/dall-e-3 - Azure DALL-E

    Audio Models:
    - tts-1 - OpenAI TTS
    - tts-1-hd - OpenAI TTS HD
    - gpt-4o-mini-tts - GPT-4o Mini TTS
    """

    def __init__(self, api_key: Optional[str] = None):
        self._api_key = api_key

    @property
    def name(self) -> str:
        return "litellm"

    @property
    def supported_modalities(self) -> List[str]:
        return ["image", "audio"]

    async def generate_image(
        self,
        prompt: str,
        model: Optional[str] = None,
        size: str = "1024x1024",
        quality: str = "standard",
        style: Optional[str] = None,
        response_format: str = "url",
        **kwargs,
    ) -> MultimodalResponse:
        """Generate image using LiteLLM (DALL-E, Azure DALL-E, etc.)."""
        from agentfield import vision

        model = model or "dall-e-3"

        return await vision.generate_image_litellm(
            prompt=prompt,
            model=model,
            size=size,
            quality=quality,
            style=style,
            response_format=response_format,
            **kwargs,
        )

    async def generate_audio(
        self,
        text: str,
        model: Optional[str] = None,
        voice: str = "alloy",
        format: str = "wav",
        speed: float = 1.0,
        system: Optional[str] = None,
        **kwargs,
    ) -> MultimodalResponse:
        """Generate audio using LiteLLM TTS."""
        try:
            import litellm

            litellm.suppress_debug_info = True
        except ImportError:
            raise ImportError(
                "litellm is not installed. Install it with: pip install litellm"
            )

        model = model or "tts-1"

        try:
            response = await litellm.aspeech(
                model=model,
                input=text,
                voice=voice,
                speed=speed,
                **kwargs,
            )

            # Extract audio data
            audio_data = None
            if hasattr(response, "content"):
                import base64

                audio_data = base64.b64encode(response.content).decode("utf-8")

            audio = AudioOutput(
                data=audio_data,
                format=format,
                url=None,
            )

            return MultimodalResponse(
                text=text,
                audio=audio,
                images=[],
                files=[],
                raw_response=response,
            )

        except Exception as e:
            from agentfield.logger import log_error

            log_error(f"LiteLLM audio generation failed: {e}")
            raise


MAX_VIDEO_BYTES = 500 * 1024 * 1024  # 500 MB hard limit for video downloads
MAX_AUDIO_B64_BYTES = (
    500 * 1024 * 1024
)  # 500 MB hard limit for accumulated audio base64


def _assert_safe_download_url(url: str) -> None:
    parsed_url = urlparse(url)
    if parsed_url.scheme != "https":
        raise RuntimeError(f"Refusing to download video from non-HTTPS URL: {url}")

    hostname = parsed_url.hostname
    if not hostname:
        raise RuntimeError(f"Refusing to download video from invalid URL: {url}")

    normalized_host = hostname.lower().rstrip(".")
    if normalized_host in {"localhost", "0.0.0.0"}:
        raise RuntimeError(f"Refusing to download video from localhost: {url}")

    try:
        address = ipaddress.ip_address(normalized_host)
    except ValueError:
        return

    if (
        address.is_private
        or address.is_loopback
        or address.is_link_local
        or address.is_unspecified
        or address.is_reserved
        or address.is_multicast
    ):
        raise RuntimeError(f"Refusing to download video from private IP: {url}")


def _wrap_pcm16_bytes_as_wav(pcm: bytes, *, sample_rate: int = 24000) -> bytes:
    """Wrap raw little-endian PCM16 mono bytes in a WAV (RIFF) container."""
    import io
    import wave

    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sample_rate)
        w.writeframes(pcm)
    return buf.getvalue()


def _wrap_pcm16_as_wav_b64(pcm_b64: str, *, sample_rate: int = 24000) -> str:
    """Decode base64 PCM16 → wrap as WAV → re-encode base64."""
    import base64

    pcm = base64.b64decode(pcm_b64)
    wav = _wrap_pcm16_bytes_as_wav(pcm, sample_rate=sample_rate)
    return base64.b64encode(wav).decode("ascii")


# Second byte of an MPEG audio frame header (0xFF sync + MPEG1/2/2.5 Layer III).
_MPEG_SYNC_SECOND_BYTES = frozenset({0xFA, 0xFB, 0xF2, 0xF3})

# Containers that legitimately satisfy a requested format: Opus is carried in
# an Ogg container, and "pcm" is the same raw frames as "pcm16". Anything not
# listed is satisfied only by itself.
_AUDIO_FORMAT_ALIASES = {
    "opus": frozenset({"opus", "ogg"}),
    "pcm": frozenset({"pcm", "pcm16"}),
    "pcm16": frozenset({"pcm16", "pcm"}),
}


def _sniff_audio_container(data: bytes) -> Optional[str]:
    """Identify an audio container from the leading magic bytes of ``data``.

    Returns ``"mp3"``, ``"wav"``, ``"flac"`` or ``"ogg"`` when ``data`` starts
    with that container's signature, and ``None`` when nothing matches — which,
    for OpenRouter's chat-completions audio modality, means the payload is raw
    little-endian PCM16 frames carrying no container at all.
    """
    if len(data) < 4:
        return None
    if data[:3] == b"ID3":
        return "mp3"
    if data[0] == 0xFF and data[1] in _MPEG_SYNC_SECOND_BYTES:
        return "mp3"
    if data[:4] == b"RIFF" and data[8:12] == b"WAVE":
        return "wav"
    if data[:4] == b"fLaC":
        return "flac"
    if data[:4] == b"OggS":
        return "ogg"
    return None


def _label_streamed_audio(
    b64_data: str, requested_format: str, *, model: str = ""
) -> tuple[str, str]:
    """Label streamed OpenRouter audio by what the bytes actually are.

    OpenRouter's music models ignore the requested ``audio.format`` and answer
    with whatever container the upstream model produces (``google/lyria-3-*``
    currently always returns MP3). Trusting the requested format therefore
    mislabels — and, when it triggers a client-side RIFF wrap, corrupts — the
    result, so the decoded bytes are sniffed instead:

    * a recognised container wins: the payload is returned untouched and
      labelled with the container that was found;
    * no recognised container means raw PCM16 frames, which are wrapped in a
      24 kHz mono RIFF/WAVE header when the caller asked for ``wav`` and passed
      through labelled ``pcm16`` otherwise.

    A single warning is logged whenever the container actually present differs
    from the one the caller asked for.

    Returns ``(b64_data, format)``.
    """
    import base64

    if not b64_data:
        return b64_data, requested_format

    try:
        raw = base64.b64decode(b64_data)
    except ValueError:
        # Undecodable payload — nothing to sniff, hand it back as requested.
        return b64_data, requested_format

    detected = _sniff_audio_container(raw)
    container = detected or "pcm16"

    if detected is not None:
        result_format = detected
    elif requested_format == "wav":
        b64_data = _wrap_pcm16_as_wav_b64(b64_data, sample_rate=24000)
        result_format = "wav"
    else:
        # No container at all: these are raw PCM16 frames whatever was asked
        # for. Say so rather than stamping them with a label that is untrue.
        result_format = "pcm16"

    wrapped_raw_pcm = detected is None and requested_format == "wav"
    satisfied = _AUDIO_FORMAT_ALIASES.get(requested_format, {requested_format})
    if container not in satisfied and not wrapped_raw_pcm:
        from agentfield.logger import log_warn

        log_warn(
            f"OpenRouter returned {container} audio for "
            f"{model or 'the requested model'} but format={requested_format!r} "
            f"was requested; labelling the result as {result_format!r}."
        )

    return b64_data, result_format


class OpenRouterProvider(MediaProvider):
    """
    OpenRouter provider for image generation via chat completions.

    Uses the modalities parameter with chat completions API for image generation.

    Supports models like:
    - google/gemini-3.1-flash-image-preview
    - Other OpenRouter models with image generation capabilities
    """

    _VIDEO_ERROR_MESSAGES = {
        400: "Bad request — check model name and parameters",
        401: "Invalid API key",
        402: "Insufficient credits",
        429: "Rate limited — try again later",
        500: "OpenRouter server error",
    }

    def __init__(self, api_key: Optional[str] = None):
        self._api_key = api_key
        # Per-instance cache of model metadata (output_modalities) so we can
        # route requests to the right OpenRouter endpoint without re-fetching
        # on every call. Keyed by the stripped model id ("hexgrad/kokoro-82m").
        self._model_meta_cache: Dict[str, Dict[str, Any]] = {}

    @property
    def name(self) -> str:
        return "openrouter"

    @property
    def supported_modalities(self) -> List[str]:
        return ["image", "video", "audio", "music"]

    @staticmethod
    def _strip_or_prefix(model: str) -> str:
        return model[len("openrouter/") :] if model.startswith("openrouter/") else model

    async def _fetch_model_meta(self, model: str) -> Dict[str, Any]:
        """Fetch + cache OpenRouter model metadata (output_modalities etc.).

        On any error, returns an empty dict so callers can fall back to
        defaults rather than fail the user's call.
        """
        import os

        import aiohttp

        stripped = self._strip_or_prefix(model)
        cached = self._model_meta_cache.get(stripped)
        if cached is not None:
            return cached

        api_key = self._api_key or os.environ.get("OPENROUTER_API_KEY", "")
        if not api_key:
            return {}

        url = f"https://openrouter.ai/api/v1/models/{stripped}/endpoints"
        headers = merge_attribution_headers({"Authorization": f"Bearer {api_key}"})
        try:
            timeout = aiohttp.ClientTimeout(total=10.0)
            async with aiohttp.ClientSession(timeout=timeout) as session:
                async with session.get(url, headers=headers) as resp:
                    if resp.status != 200:
                        return {}
                    payload = await resp.json()
        except Exception:
            return {}

        data = payload.get("data", {}) if isinstance(payload, dict) else {}
        arch = data.get("architecture", {}) if isinstance(data, dict) else {}
        meta = {
            "id": data.get("id", stripped),
            "output_modalities": list(arch.get("output_modalities", []) or []),
            "input_modalities": list(arch.get("input_modalities", []) or []),
        }
        self._model_meta_cache[stripped] = meta
        return meta

    async def generate_image(
        self,
        prompt: str,
        model: Optional[str] = None,
        size: str = "1024x1024",
        quality: str = "standard",
        image_urls: Optional[List[str]] = None,
        image_config: Optional[Dict[str, Any]] = None,
        extra: Optional[Dict[str, Any]] = None,
        **kwargs,
    ) -> MultimodalResponse:
        """Generate image using OpenRouter's chat completions API.

        Args:
            prompt: Text description for image generation.
            model: OpenRouter model (defaults to
                ``google/gemini-3.1-flash-image-preview``).
            size: Image dimensions (model-specific).
            quality: Quality hint (model-specific).
            image_urls: Optional reference / source images for image+text→image
                models (e.g. ``x-ai/grok-imagine-image-quality``). Each entry can
                be an http(s) URL or a ``data:`` URL.
            image_config: OpenRouter-specific extras — ``aspect_ratio``,
                ``image_size``, ``strength``, ``style``, ``rgb_colors``,
                ``background_rgb_color``, ``super_resolution_references``,
                ``font_inputs``.
            extra: Arbitrary passthrough fields merged into the completion
                request (e.g. model-specific switches).
        """
        import os

        import aiohttp

        api_key = self._api_key or os.environ.get("OPENROUTER_API_KEY")
        if not api_key:
            raise ValueError(
                "OpenRouter API key required. Set OPENROUTER_API_KEY env var "
                "or pass api_key to OpenRouterProvider."
            )

        model = model or "openrouter/google/gemini-3.1-flash-image-preview"

        send_model = self._strip_or_prefix(model)

        user_content: Any = prompt
        if image_urls:
            user_content = [{"type": "text", "text": prompt}] + [
                {"type": "image_url", "image_url": {"url": url}} for url in image_urls
            ]

        body: Dict[str, Any] = {
            "model": send_model,
            "messages": [{"role": "user", "content": user_content}],
            "modalities": ["image"],
        }
        if size:
            body["size"] = size
        if quality:
            body["quality"] = quality
        if image_config is not None:
            body["image_config"] = image_config
        if extra:
            body.update(extra)
        if kwargs:
            body.update(kwargs)

        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }
        headers = merge_attribution_headers(headers)

        timeout = aiohttp.ClientTimeout(total=120.0)
        async with aiohttp.ClientSession(timeout=timeout) as session:

            async def post(request_body: Dict[str, Any]):
                """POST once. Returns (ok, status, detail_text, payload)."""
                async with session.post(
                    "https://openrouter.ai/api/v1/chat/completions",
                    headers=headers,
                    json=request_body,
                ) as resp:
                    if resp.status >= 400:
                        return False, resp.status, await resp.text(), None
                    return True, resp.status, "", await resp.json()

            def fail(status: int, detail: str) -> RuntimeError:
                return RuntimeError(
                    f"OpenRouter image generation failed ({status}): {detail[:500]}"
                )

            # OpenRouter answers a 404 carrying "No endpoints found that support
            # the requested output modalities" when routing lands on an upstream
            # replica without the image modality (transient, issue #588) or when
            # no upstream provider accepts the requested image_config
            # (deterministic, issue #586). Retry the transient case; strip
            # image_config once for the deterministic one. Every other failure
            # raises on the first response.
            last_status = 0
            last_detail = ""
            for attempt in range(openrouter_retry.NO_ENDPOINTS_TOTAL_ATTEMPTS):
                ok, status, detail, payload = await post(body)
                if ok:
                    break
                if not (
                    status == 404 and openrouter_retry.is_no_endpoints_error(detail)
                ):
                    raise fail(status, detail)
                last_status, last_detail = status, detail
                if attempt < len(openrouter_retry.NO_ENDPOINTS_INTER_SLEEPS):
                    await openrouter_retry.sleep(
                        openrouter_retry.NO_ENDPOINTS_INTER_SLEEPS[attempt]
                    )
            else:
                # Retries exhausted. A falsy image_config (absent or {}) produces
                # an identical wire call whether stripped or not, so there is
                # nothing left to try.
                if not body.get("image_config"):
                    raise fail(last_status, last_detail)

                from agentfield.logger import log_warn

                log_warn(
                    "OpenRouter returned 'No endpoints found' after retries; "
                    "retrying once with image_config stripped (no upstream "
                    "provider accepted the requested image_config)."
                )
                stripped = {k: v for k, v in body.items() if k != "image_config"}
                await openrouter_retry.sleep(openrouter_retry.NO_ENDPOINTS_STRIP_SLEEP)
                ok, status, detail, payload = await post(stripped)
                if not ok:
                    raise fail(status, detail)

        images: List[ImageOutput] = []
        text_content = ""

        def add_image_url(url: Optional[str]) -> None:
            if not url:
                return
            b64_json = None
            if url.startswith("data:image/") and "base64," in url:
                b64_json = url.split("base64,", 1)[1]
            images.append(ImageOutput(url=url, b64_json=b64_json, revised_prompt=None))

        for choice in payload.get("choices", []) or []:
            message = choice.get("message", {}) or {}
            content = message.get("content")
            if isinstance(content, str):
                text_content += content
            elif isinstance(content, list):
                for part in content:
                    if not isinstance(part, dict):
                        continue
                    if part.get("type") == "text":
                        text_content += str(part.get("text") or "")
                    elif part.get("type") in ("image_url", "image"):
                        image_url = part.get("image_url") or {}
                        if isinstance(image_url, dict):
                            add_image_url(image_url.get("url"))
            for img in message.get("images", []) or []:
                if not isinstance(img, dict):
                    continue
                image_url = img.get("image_url") or {}
                if isinstance(image_url, dict):
                    add_image_url(image_url.get("url"))

        return MultimodalResponse(
            text=text_content or prompt,
            audio=None,
            images=images,
            files=[],
            raw_response=payload,
        )

    async def generate_video(
        self,
        prompt: str,
        model: Optional[str] = None,
        image_url: Optional[str] = None,
        duration: Optional[float] = None,
        resolution: Optional[str] = None,
        aspect_ratio: Optional[str] = None,
        generate_audio: Optional[bool] = None,
        seed: Optional[int] = None,
        frame_images: Optional[List[Dict]] = None,
        input_references: Optional[List[Dict]] = None,
        extra: Optional[Dict[str, Any]] = None,
        poll_interval: float = 30.0,
        timeout: float = 600.0,
        **kwargs,
    ) -> MultimodalResponse:
        """
        Generate video using OpenRouter's async video API.

        Submits a job to POST /api/v1/videos, polls until completed,
        then downloads the video content.

        Args:
            prompt: Text description for video generation
            model: OpenRouter video model name
            image_url: Optional input image for image-to-video
            duration: Video duration in seconds
            resolution: Video resolution (e.g., "1080p")
            aspect_ratio: Aspect ratio (e.g., "16:9")
            generate_audio: Whether to generate audio track
            seed: Random seed for reproducibility
            frame_images: List of frame image dicts for guided generation
            input_references: List of reference input dicts
            poll_interval: Seconds between status polls (default 30)
            timeout: Maximum wait time in seconds (default 600)
            **kwargs: Additional parameters passed to the API

        Returns:
            MultimodalResponse with video in both files[] and videos[]
        """
        import asyncio
        import os
        import time

        import aiohttp

        api_key = self._api_key or os.environ.get("OPENROUTER_API_KEY")
        if not api_key:
            raise ValueError(
                "OpenRouter API key required. Set OPENROUTER_API_KEY env var "
                "or pass api_key to OpenRouterProvider."
            )

        base_url = "https://openrouter.ai/api/v1"
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }
        headers = merge_attribution_headers(headers)

        # Strip openrouter/ prefix from model name
        video_model = model or "openrouter/google/veo-2.0-generate-001"
        if video_model.startswith("openrouter/"):
            video_model = video_model[len("openrouter/") :]

        # Build request body
        body: Dict[str, Any] = {
            "model": video_model,
            "prompt": prompt,
        }
        if duration is not None:
            body["duration"] = duration
        if resolution is not None:
            body["resolution"] = resolution
        if aspect_ratio is not None:
            body["aspect_ratio"] = aspect_ratio
        if generate_audio is not None:
            body["generate_audio"] = generate_audio
        if seed is not None:
            body["seed"] = seed
        if frame_images is not None:
            body["frame_images"] = frame_images
        if input_references is not None:
            body["input_references"] = input_references
        if image_url is not None:
            body["image_url"] = image_url
        if extra:
            body.update(extra)

        _error_messages = self._VIDEO_ERROR_MESSAGES

        async with aiohttp.ClientSession() as session:
            # Step 1: Submit video generation job
            async with session.post(
                f"{base_url}/videos", headers=headers, json=body
            ) as resp:
                if resp.status != 202:
                    error_msg = _error_messages.get(
                        resp.status, f"Unexpected status {resp.status}"
                    )
                    detail = await resp.text()
                    raise RuntimeError(
                        f"OpenRouter video submit failed: {error_msg} — {detail[:500]}"
                    )
                submit_data = await resp.json()

            job_id = submit_data.get("id")
            if not job_id:
                raise RuntimeError(
                    f"OpenRouter video submit returned no job id: {submit_data}"
                )
            if not re.match(r"^[a-zA-Z0-9_-]+$", job_id):
                raise RuntimeError(f"OpenRouter returned invalid job id: {job_id!r}")

            # Step 2: Poll for completion
            poll_url = f"{base_url}/videos/{job_id}"
            start_time = time.monotonic()
            poll_data: Dict[str, Any] = {}

            MAX_POLL_RETRIES = 3
            consecutive_errors = 0

            while True:
                elapsed = time.monotonic() - start_time
                if elapsed >= timeout:
                    raise TimeoutError(
                        f"OpenRouter video generation timed out after {timeout}s "
                        f"(job {job_id})"
                    )

                try:
                    async with session.get(poll_url, headers=headers) as resp:
                        if resp.status in (502, 503, 504):
                            consecutive_errors = consecutive_errors + 1
                            if consecutive_errors >= MAX_POLL_RETRIES:
                                detail = await resp.text()
                                raise RuntimeError(
                                    f"OpenRouter video poll failed after "
                                    f"{MAX_POLL_RETRIES} retries: "
                                    f"HTTP {resp.status} — {detail[:500]}"
                                )
                            await asyncio.sleep(poll_interval)
                            continue
                        if resp.status != 200:
                            error_msg = _error_messages.get(
                                resp.status, f"Unexpected status {resp.status}"
                            )
                            detail = await resp.text()
                            raise RuntimeError(
                                f"OpenRouter video poll failed: "
                                f"{error_msg} — {detail[:500]}"
                            )
                        consecutive_errors = 0
                        poll_data = await resp.json()
                except aiohttp.ClientError:
                    consecutive_errors = consecutive_errors + 1
                    if consecutive_errors >= MAX_POLL_RETRIES:
                        raise
                    await asyncio.sleep(poll_interval)
                    continue

                status = poll_data.get("status", "")
                if status == "completed":
                    break
                elif status == "failed":
                    error = poll_data.get("error", "unknown error")
                    raise RuntimeError(
                        f"OpenRouter video generation failed: {error} (job {job_id})"
                    )
                # else pending/in_progress — keep polling

                await asyncio.sleep(poll_interval)

            # Step 3: Download video from unsigned URL
            unsigned_urls = poll_data.get("unsigned_urls", [])
            if not unsigned_urls:
                raise RuntimeError(
                    f"OpenRouter video completed but no URLs returned (job {job_id})"
                )

            video_url = unsigned_urls[0]
            _assert_safe_download_url(video_url)

            # OpenRouter's "unsigned_urls" are served from openrouter.ai itself
            # and require the same Bearer auth as the API. CDN-hosted URLs
            # (other hosts) don't need auth — strip in that case.
            from urllib.parse import urlparse

            download_headers = (
                headers
                if (urlparse(video_url).hostname or "").endswith("openrouter.ai")
                else {}
            )

            video_data_bytes: Optional[bytes] = None
            async with session.get(video_url, headers=download_headers) as resp:
                if resp.status != 200:
                    raise RuntimeError(
                        f"Failed to download video from {video_url}: HTTP {resp.status}"
                    )
                content_length = resp.headers.get("Content-Length")
                if content_length and int(content_length) > MAX_VIDEO_BYTES:
                    raise RuntimeError(
                        f"Video too large ({int(content_length)} bytes). "
                        f"Max: {MAX_VIDEO_BYTES}"
                    )
                video_data_bytes = await resp.read()
                if len(video_data_bytes) > MAX_VIDEO_BYTES:
                    raise RuntimeError(
                        f"Video download exceeded {MAX_VIDEO_BYTES} byte limit"
                    )

        # Build response objects
        import base64

        video_b64 = base64.b64encode(video_data_bytes).decode("utf-8")
        usage_data = poll_data.get("usage", {})
        cost = usage_data.get("cost")

        file_out = FileOutput(
            url=video_url,
            data=video_b64,
            mime_type="video/mp4",
            filename="generated_video.mp4",
        )
        video_out = VideoOutput(
            url=video_url,
            data=video_b64,
            mime_type="video/mp4",
            filename="generated_video.mp4",
            cost_usd=cost,
        )

        return MultimodalResponse(
            text=prompt,
            audio=None,
            images=[],
            files=[file_out],
            videos=[video_out],
            raw_response=poll_data,
            cost_usd=cost,
        )

    async def _stream_openrouter_audio(
        self,
        payload: Dict[str, Any],
        headers: Dict[str, str],
        *,
        timeout: float = 300.0,
        label: str = "audio",
    ) -> tuple:
        """
        Shared SSE streaming helper for audio and music generation.

        Handles: SSE line-delimited parsing via readline(), chunk accumulation
        with size limit, timeout, and error truncation.

        Args:
            payload: JSON body for the chat completions request
            headers: HTTP headers including Authorization
            timeout: Total request timeout in seconds (default 300)
            label: Label for error messages ("audio" or "music")

        Returns:
            Tuple of (b64_data: str, transcript: str)
        """
        import json as json_mod

        import aiohttp

        client_timeout = aiohttp.ClientTimeout(total=timeout)

        # Music models can send very large SSE lines (>128KB of base64
        # audio data per chunk), exceeding aiohttp's default 64KB
        # readline limit.  We read raw chunks and split on newlines
        # ourselves to avoid LineTooLong errors.
        _CHUNK_SIZE = 256 * 1024  # 256 KB read chunks

        b64_chunks: list = []
        transcript_parts: list = []
        total_size = 0

        async with aiohttp.ClientSession(timeout=client_timeout) as session:
            async with session.post(
                "https://openrouter.ai/api/v1/chat/completions",
                json=payload,
                headers=headers,
            ) as resp:
                if resp.status != 200:
                    body = await resp.text()
                    raise RuntimeError(
                        f"OpenRouter {label} request failed ({resp.status}): "
                        f"{body[:500]}"
                    )

                # Manual SSE line parsing to handle arbitrarily long lines
                buf = b""
                done = False
                async for raw_chunk in resp.content.iter_any():
                    if done:
                        break
                    buf += raw_chunk
                    while b"\n" in buf:
                        raw_line, buf = buf.split(b"\n", 1)
                        decoded = raw_line.decode("utf-8", errors="replace").strip()
                        # The space after ``data:`` is optional in SSE.
                        if not decoded.startswith("data:"):
                            continue
                        data_str = decoded[len("data:") :].lstrip()
                        if data_str == "[DONE]":
                            done = True
                            break
                        try:
                            event = json_mod.loads(data_str)
                        except json_mod.JSONDecodeError:
                            continue
                        if not isinstance(event, dict):
                            # Valid JSON that is not an event object (``null``,
                            # a number, ...) carries no audio; skip it.
                            continue

                        # OpenRouter reports mid-stream failures as an
                        # in-band ``{"error": {...}}`` event on an HTTP 200.
                        if event.get("error"):
                            err = event["error"]
                            msg = (
                                err.get("message")
                                if isinstance(err, dict)
                                else None
                            ) or str(err)
                            raise RuntimeError(
                                f"OpenRouter {label} stream failed: {msg}"
                            )

                        choices = event.get("choices", [])
                        if not choices:
                            continue
                        delta = choices[0].get("delta", {})
                        audio_delta = delta.get("audio", {})
                        if audio_delta.get("data"):
                            chunk = audio_delta["data"]
                            total_size += len(chunk)
                            if total_size > MAX_AUDIO_B64_BYTES:
                                raise RuntimeError(
                                    f"Audio base64 data exceeded "
                                    f"{MAX_AUDIO_B64_BYTES} byte limit"
                                )
                            b64_chunks.append(chunk)
                        if audio_delta.get("transcript"):
                            transcript_parts.append(audio_delta["transcript"])

        b64_full = "".join(b64_chunks)
        transcript = "".join(transcript_parts)
        return b64_full, transcript

    async def generate_audio(
        self,
        text: str,
        model: Optional[str] = None,
        voice: str = "alloy",
        format: str = "wav",
        speed: Optional[float] = None,
        extra: Optional[Dict[str, Any]] = None,
        system: Optional[str] = None,
        **kwargs,
    ) -> MultimodalResponse:
        """
        Generate audio via OpenRouter, auto-routing to the right endpoint.

        OpenRouter exposes two API surfaces for audio output:
          - ``POST /audio/speech`` (OpenAI-compatible TTS) — used by dedicated
            TTS models like ``hexgrad/kokoro-82m`` whose ``output_modalities``
            is ``["speech"]``.
          - ``POST /chat/completions`` with ``modalities=["text","audio"]``
            SSE streaming — used by chat-audio models like the ``openai/gpt-audio``
            family whose ``output_modalities`` contains ``"audio"``.

        We fetch the model's metadata once (cached per provider instance) and
        pick the right path. On metadata failure we default to ``/audio/speech``
        because it covers the broader population of TTS models.

        Args:
            text: Text to convert to speech
            model: OpenRouter model ID (e.g., "openai/gpt-audio-mini",
                "hexgrad/kokoro-82m"). Default: ``hexgrad/kokoro-82m``.
            voice: Voice identifier (model-specific — e.g. ``alloy`` for
                OpenAI, ``af_bella`` for Kokoro)
            format: Audio format. ``/audio/speech`` models accept
                wav / mp3 / flac / opus / aac; chat-audio models
                (``openai/gpt-audio*``) can only deliver ``pcm16``, so only
                ``pcm16`` and ``wav`` (wrapped client-side from pcm16) are
                accepted there — any other value raises ``ValueError``.
            speed: Optional speech speed for ``/audio/speech`` models.
            extra: Optional extra request fields for ``/audio/speech`` models.
            system: Optional system instructions for chat-completions audio
                models. Ignored for ``/audio/speech`` models.
            **kwargs: Additional parameters (timeout overrides default 300s)

        Returns:
            MultimodalResponse with generated audio

        Raises:
            ValueError: if a chat-audio model is asked for a container other
                than ``pcm16``/``wav`` (raised before the generation request
                is sent).
        """
        import os

        api_key = self._api_key or os.environ.get("OPENROUTER_API_KEY", "")
        if not api_key:
            raise ValueError(
                "OpenRouter API key required. Set OPENROUTER_API_KEY env var or pass api_key."
            )

        send_model = self._strip_or_prefix(model or "hexgrad/kokoro-82m")
        if send_model == "hexgrad/kokoro-82m" and voice == "alloy":
            voice = "af_alloy"

        audio_format = format
        supported_formats = {"wav", "mp3", "flac", "opus", "pcm16", "pcm"}
        if audio_format not in supported_formats:
            audio_format = "wav"

        timeout = kwargs.pop("timeout", 300.0)
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }
        headers = merge_attribution_headers(headers)

        meta = await self._fetch_model_meta(send_model)
        output_mods = meta.get("output_modalities") or []
        # Choose path: TTS-only models advertise "speech"; chat-audio models
        # advertise "audio". If metadata is missing, prefer /audio/speech as
        # the broader-compat default.
        use_speech_endpoint = ("speech" in output_mods) or (not output_mods)
        if "audio" in output_mods and "speech" not in output_mods:
            use_speech_endpoint = False

        if use_speech_endpoint:
            audio_b64, mime = await self._openrouter_audio_speech(
                text=text,
                model=send_model,
                voice=voice,
                requested_format=audio_format,
                headers=headers,
                timeout=timeout,
                speed=speed,
                extra=extra,
            )
            audio_output = AudioOutput(
                data=audio_b64 if audio_b64 else None,
                format=audio_format,
                url=None,
            )
            return MultimodalResponse(
                text=text,
                audio=audio_output if audio_b64 else None,
                images=[],
                files=[],
                raw_response={
                    "endpoint": "audio/speech",
                    "model": send_model,
                    "mime_type": mime,
                },
            )

        # Chat-completions audio modality path (gpt-audio family).
        # OpenRouter's gateway rejects stream=false for *any* audio-output
        # request, and the streaming transport only ever emits pcm16 deltas —
        # so pcm16 is the only container this route can deliver. Refuse the
        # impossible formats here, before a request is spent on a 400. (The
        # /audio/speech route above is unaffected and still serves
        # mp3/flac/opus/aac.)
        if audio_format not in ("wav", "pcm16"):
            raise ValueError(
                f"format={audio_format!r} is not available from OpenRouter "
                f"chat-audio models: the audio modality delivers pcm16 only. "
                f"Use format='pcm16', or format='wav' to have the pcm16 "
                f"stream wrapped in a RIFF container client-side."
            )

        wire_format = "pcm16"
        messages = [{"role": "user", "content": text}]
        if system is not None:
            messages.insert(0, {"role": "system", "content": system})
        payload = {
            "model": send_model,
            "messages": messages,
            "modalities": ["text", "audio"],
            "audio": {"voice": voice, "format": wire_format},
            "stream": True,
        }
        b64_full, transcript = await self._stream_openrouter_audio(
            payload, headers, timeout=timeout, label="audio"
        )

        # Re-wrap pcm16 -> wav if user asked for wav.
        if audio_format == "wav" and b64_full:
            b64_full = _wrap_pcm16_as_wav_b64(b64_full, sample_rate=24000)

        audio_output = AudioOutput(
            data=b64_full if b64_full else None,
            format=audio_format,
            url=None,
        )
        return MultimodalResponse(
            text=transcript or text,
            audio=audio_output if b64_full else None,
            images=[],
            files=[],
            raw_response={"transcript": transcript, "model": send_model},
        )

    async def _openrouter_audio_speech(
        self,
        *,
        text: str,
        model: str,
        voice: str,
        requested_format: str,
        headers: Dict[str, str],
        timeout: float,
        speed: Optional[float] = None,
        extra: Optional[Dict[str, Any]] = None,
    ) -> tuple:
        """Call ``POST /api/v1/audio/speech`` and return ``(b64_data, mime)``.

        Handles format translation: when the caller wants ``wav`` we ask the
        upstream for ``pcm`` and wrap it in a WAV header ourselves (24 kHz
        mono int16 — the rate that current OpenRouter TTS endpoints emit).
        """
        import base64

        import aiohttp

        # Map caller's format → upstream response_format
        if requested_format in ("wav", "pcm", "pcm16"):
            wire_format = "pcm"
        else:
            wire_format = requested_format  # mp3 / flac / opus / aac

        body: Dict[str, Any] = {
            "model": model,
            "input": text,
            "voice": voice,
            "response_format": wire_format,
        }
        if speed is not None:
            body["speed"] = speed
        if extra:
            body.update(extra)

        client_timeout = aiohttp.ClientTimeout(total=timeout)
        async with aiohttp.ClientSession(timeout=client_timeout) as session:
            async with session.post(
                "https://openrouter.ai/api/v1/audio/speech",
                json=body,
                headers=headers,
            ) as resp:
                content_type = resp.headers.get("Content-Type", "")
                if resp.status >= 400:
                    detail = await resp.text()
                    raise RuntimeError(
                        f"OpenRouter audio/speech request failed "
                        f"({resp.status}): {detail[:500]}"
                    )
                audio_bytes = await resp.read()

        if requested_format == "wav":
            wav_bytes = _wrap_pcm16_bytes_as_wav(audio_bytes, sample_rate=24000)
            return base64.b64encode(wav_bytes).decode("ascii"), "audio/wav"

        return base64.b64encode(audio_bytes).decode("ascii"), content_type

    async def generate_music(
        self,
        prompt: str,
        model: Optional[str] = None,
        duration: Optional[int] = None,
        **kwargs,
    ) -> MultimodalResponse:
        """
        Generate music via OpenRouter using a music-capable model.

        Always uses SSE streaming chat completions with the audio modality:
        OpenRouter's music models reject a non-streaming audio request with
        ``Audio output requires stream: true``, so the transport does not vary
        with the requested format.

        The requested ``format`` is forwarded as ``audio.format``, but current
        music models ignore it — ``google/lyria-3-*`` answers with MP3 whatever
        is asked for. The returned container is therefore detected from the
        bytes and reported on ``response.audio.format``, and a mismatch with
        the requested format is logged once. A payload with no container header
        is treated as raw PCM16 and wrapped in a 24 kHz mono WAV container when
        ``wav`` was requested.

        Args:
            prompt: Text description of the music to generate
            model: Music model (defaults to "google/lyria-3-pro-preview")
            duration: Duration hint in seconds (must be >0 and <=600)
            **kwargs: Additional parameters (``format`` defaults to ``wav``;
                ``timeout`` overrides the default 300s)

        Returns:
            MultimodalResponse with generated audio. The container and sample
            rate are whatever the model produced — ``google/lyria-3-pro-preview``
            currently returns MP3 at 44.1 kHz stereo — and the detected
            container is reported on ``response.audio.format``.
        """
        import os

        api_key = self._api_key or os.environ.get("OPENROUTER_API_KEY", "")
        if not api_key:
            raise ValueError(
                "OpenRouter API key required. Set OPENROUTER_API_KEY env var or pass api_key."
            )

        send_model = model or "google/lyria-3-pro-preview"
        if send_model.startswith("openrouter/"):
            send_model = send_model[len("openrouter/") :]

        # Validate duration
        if duration is not None:
            if duration <= 0 or duration > 600:
                raise ValueError(f"duration must be > 0 and <= 600, got {duration}")

        # Build the user message with optional duration hint
        user_content = prompt
        if duration is not None:
            user_content = f"{prompt} (duration: {duration} seconds)"

        audio_format = kwargs.pop("format", "wav")
        timeout = kwargs.pop("timeout", 300.0)

        # Music models require stream=true for *any* audio output — a
        # non-streaming request is rejected with "Audio output requires
        # stream: true" regardless of audio.format. The requested format is
        # forwarded unchanged (models ignore it today); the container that
        # actually comes back is detected from the bytes below.
        payload = {
            "model": send_model,
            "messages": [{"role": "user", "content": user_content}],
            "modalities": ["text", "audio"],
            "audio": {"format": audio_format},
            "stream": True,
        }

        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }
        headers = merge_attribution_headers(headers)

        b64_full, transcript = await self._stream_openrouter_audio(
            payload, headers, timeout=timeout, label="music"
        )

        b64_full, result_format = _label_streamed_audio(
            b64_full, audio_format, model=send_model
        )

        audio_output = AudioOutput(
            data=b64_full if b64_full else None,
            format=result_format,
            url=None,
        )

        return MultimodalResponse(
            text=transcript or prompt,
            audio=audio_output if b64_full else None,
            images=[],
            files=[],
            raw_response={"transcript": transcript, "model": send_model},
        )


WAVESPEED_BASE_URL = "https://api.wavespeed.ai"
WAVESPEED_DEFAULT_IMAGE_MODEL = "bytedance/seedream-v5.5"
WAVESPEED_DEFAULT_VIDEO_MODEL = "alibaba/wan-3.0/text-to-video"
WAVESPEED_DEFAULT_IMAGE_TO_VIDEO_MODEL = "alibaba/wan-3.0/image-to-video"
WAVESPEED_DEFAULT_AUDIO_MODEL = "wavespeed-ai/qwen3-tts/text-to-speech"
WAVESPEED_MAX_DOWNLOAD_REDIRECTS = 3
# Seconds a submit may wait for bytes. Sync-mode submissions
# (``enable_sync_mode``) hold the response open while the model runs, which can
# take longer than the default window.
WAVESPEED_SUBMIT_READ_TIMEOUT = 60.0
WAVESPEED_SYNC_SUBMIT_READ_TIMEOUT = 150.0
# Terminal states after which a prediction can never complete.
WAVESPEED_FAILED_STATUSES = frozenset(
    {"failed", "cancelled", "canceled", "timeout", "deleted"}
)
# A model id is a path under /api/v3/: slash-separated segments that start with
# a letter or digit, so dot segments, query or fragment characters, backslashes
# and whitespace cannot change the request path.
_WAVESPEED_MODEL_ID = re.compile(
    r"[A-Za-z0-9][A-Za-z0-9._-]*(?:/[A-Za-z0-9][A-Za-z0-9._-]*)*"
)


class WaveSpeedProvider(MediaProvider):
    """
    WaveSpeedAI provider for image, audio, and video generation.

    Every model is called through the same asynchronous REST API: the model
    input is submitted to ``POST /api/v3/{model}`` and the prediction is
    polled at ``GET /api/v3/predictions/{id}/result`` until it completes.
    Any model id from the WaveSpeedAI catalogue can be passed as ``model``;
    model-specific inputs (``aspect_ratio``, ``resolution``, ``seed``, ...)
    are passed through as keyword arguments unchanged.

    Through ``AgentAI`` the models are routed with the ``wavespeed/`` prefix,
    e.g. ``model="wavespeed/bytedance/seedream-v5.5"``.

    Defaults:
    - Image: ``bytedance/seedream-v5.5``
    - Video: ``alibaba/wan-3.0/text-to-video`` (``alibaba/wan-3.0/image-to-video``
      when ``image_url`` is given)
    - Audio: ``wavespeed-ai/qwen3-tts/text-to-speech``

    Requires WAVESPEED_API_KEY environment variable or explicit api_key.

    Example:
        provider = WaveSpeedProvider()
        result = await provider.generate_image(
            "A lighthouse on a cliff at sunrise",
            aspect_ratio="16:9",
        )
        result.images[0].save("lighthouse.png")
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        poll_interval: float = 1.0,
        timeout: float = 600.0,
    ):
        """
        Initialize WaveSpeedAI provider.

        Args:
            api_key: WaveSpeedAI API key. If not provided, uses
                WAVESPEED_API_KEY env var.
            base_url: API base URL (defaults to https://api.wavespeed.ai).
            poll_interval: Seconds between result polls.
            timeout: Maximum seconds to wait for a prediction to finish.
        """
        self._api_key = api_key
        self._base_url = (base_url or WAVESPEED_BASE_URL).rstrip("/")
        self._poll_interval = poll_interval
        self._timeout = timeout

    @property
    def name(self) -> str:
        return "wavespeed"

    @property
    def supported_modalities(self) -> List[str]:
        return ["image", "audio", "video"]

    @staticmethod
    def _strip_prefix(model: str) -> str:
        return model[len("wavespeed/") :] if model.startswith("wavespeed/") else model

    def _require_api_key(self) -> str:
        import os

        api_key = self._api_key or os.environ.get("WAVESPEED_API_KEY")
        if not api_key:
            raise ValueError(
                "WaveSpeedAI API key required. Set WAVESPEED_API_KEY or pass "
                "api_key to WaveSpeedProvider."
            )
        return api_key

    @staticmethod
    def _unwrap(payload: Any, operation: str) -> Dict[str, Any]:
        """Return the ``data`` object of an API envelope or raise on errors."""
        if not isinstance(payload, dict):
            raise RuntimeError(f"WaveSpeedAI {operation} returned an invalid response")
        code = payload.get("code")
        if code is not None and code != 200:
            message = payload.get("message") or "unknown error"
            raise RuntimeError(f"WaveSpeedAI {operation} failed ({code}): {message}")
        data = payload.get("data")
        if not isinstance(data, dict):
            raise RuntimeError(f"WaveSpeedAI {operation} returned an invalid response")
        return data

    @staticmethod
    def _retry_after_seconds(value: Optional[str]) -> Optional[float]:
        """Parse a ``Retry-After`` header (seconds or HTTP date)."""
        if not value:
            return None
        try:
            return max(0.0, float(value))
        except ValueError:
            pass
        try:
            from datetime import datetime, timezone
            from email.utils import parsedate_to_datetime

            retry_at = parsedate_to_datetime(value)
        except (TypeError, ValueError, IndexError):
            return None
        if retry_at.tzinfo is None:
            retry_at = retry_at.replace(tzinfo=timezone.utc)
        return max(0.0, (retry_at - datetime.now(timezone.utc)).total_seconds())

    async def _poll_once(
        self, session: Any, result_url: str, headers: Dict[str, str], prediction_id: str
    ) -> Tuple[Optional[Dict[str, Any]], Optional[float]]:
        """Fetch the prediction result once.

        Returns ``(data, None)`` on success, or ``(None, retry_after)`` when
        the poll should be retried (5xx, 429, 408).
        """
        async with session.get(result_url, headers=headers) as response:
            if response.status >= 500 or response.status in (408, 429):
                return None, self._retry_after_seconds(
                    response.headers.get("Retry-After")
                )
            if response.status >= 400:
                detail = await response.text()
                raise RuntimeError(
                    f"WaveSpeedAI result for {prediction_id} failed "
                    f"({response.status}): {detail[:500]}"
                )
            return self._unwrap(await response.json(), "result"), None

    async def _run(self, model: str, payload: Dict[str, Any]) -> Dict[str, Any]:
        """Submit a prediction and poll until it completes.

        The submit request is never retried because each accepted submission
        starts a new, billed prediction. While polling, network errors, 5xx,
        429 and 408 responses are retried (honouring ``Retry-After``) until
        ``timeout``; each sleep and each poll request is bounded by the time
        remaining.
        """
        import asyncio
        import time

        import aiohttp

        send_model = self._strip_prefix(model).strip().strip("/")
        if not send_model:
            raise ValueError("WaveSpeedAI generation requires a model")
        if not _WAVESPEED_MODEL_ID.fullmatch(send_model):
            raise ValueError(
                f"Invalid WaveSpeedAI model id {send_model!r}: expected "
                "slash-separated names such as 'bytedance/seedream-v5.5'"
            )
        if payload.get("enable_base64_output"):
            raise ValueError(
                "WaveSpeedAI inline base64 output is not supported: outputs are "
                "returned as URLs. Remove enable_base64_output."
            )
        headers = {
            "Authorization": f"Bearer {self._require_api_key()}",
            "Content-Type": "application/json",
        }
        timeout = aiohttp.ClientTimeout(
            total=None,
            connect=30.0,
            sock_read=(
                WAVESPEED_SYNC_SUBMIT_READ_TIMEOUT
                if payload.get("enable_sync_mode")
                else WAVESPEED_SUBMIT_READ_TIMEOUT
            ),
        )
        async with aiohttp.ClientSession(timeout=timeout) as session:
            # Redirects are never followed on submit: replaying the POST to
            # another location could start a second billed prediction.
            async with session.post(
                f"{self._base_url}/api/v3/{send_model}",
                headers=headers,
                json=payload,
                allow_redirects=False,
            ) as response:
                if 300 <= response.status < 400:
                    raise RuntimeError(
                        f"WaveSpeedAI submit was redirected ({response.status}); "
                        "refusing to follow it because the request may already "
                        "have been accepted"
                    )
                if response.status >= 400:
                    detail = await response.text()
                    raise RuntimeError(
                        f"WaveSpeedAI submit failed ({response.status}): {detail[:500]}"
                    )
                data = self._unwrap(await response.json(), "submit")

            prediction_id = data.get("id")
            if not prediction_id:
                raise RuntimeError("WaveSpeedAI submit returned no prediction id")
            if str(prediction_id) in (".", ".."):
                raise RuntimeError(
                    "WaveSpeedAI submit returned an invalid prediction id"
                )
            result_url = (
                f"{self._base_url}/api/v3/predictions/"
                f"{quote(str(prediction_id), safe='')}/result"
            )
            deadline = time.monotonic() + self._timeout
            delay = self._poll_interval
            while True:
                status = data.get("status")
                if status == "completed":
                    return data
                if status in WAVESPEED_FAILED_STATUSES:
                    error = data.get("error") or "unknown error"
                    raise RuntimeError(
                        f"WaveSpeedAI prediction {prediction_id} {status}: {error}"
                    )
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError(
                        f"WaveSpeedAI prediction {prediction_id} did not finish "
                        f"within {self._timeout} seconds"
                    )
                await asyncio.sleep(min(delay, remaining))
                delay = self._poll_interval
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    continue
                try:
                    polled, retry_after = await asyncio.wait_for(
                        self._poll_once(
                            session, result_url, headers, str(prediction_id)
                        ),
                        timeout=remaining,
                    )
                except (aiohttp.ClientError, asyncio.TimeoutError):
                    continue
                if polled is None:
                    if retry_after is not None:
                        delay = retry_after
                    continue
                data = polled

    @staticmethod
    def _url_label(url: str) -> str:
        """The URL without query, fragment or credentials, for error messages."""
        parsed = urlparse(url)
        return f"{parsed.scheme}://{parsed.hostname or ''}{parsed.path}"

    async def _download(self, url: str) -> bytes:
        """Download an output file within the provider timeout.

        ``timeout`` bounds the whole download, redirects included. Redirects
        are followed by hand (at most ``WAVESPEED_MAX_DOWNLOAD_REDIRECTS``) so
        every hop passes the same HTTPS and non-local check as the first URL.
        The body is read in chunks and the size limit is enforced while
        reading.
        """
        import asyncio

        import aiohttp

        timeout = aiohttp.ClientTimeout(total=self._timeout, connect=30.0)
        try:
            async with aiohttp.ClientSession(timeout=timeout) as session:
                return await asyncio.wait_for(
                    self._fetch_output(session, url), timeout=self._timeout
                )
        except asyncio.TimeoutError:
            raise TimeoutError(
                f"WaveSpeedAI output download did not finish within "
                f"{self._timeout} seconds"
            ) from None

    async def _fetch_output(self, session: Any, url: str) -> bytes:
        from yarl import URL

        current = url
        for _ in range(WAVESPEED_MAX_DOWNLOAD_REDIRECTS + 1):
            _assert_safe_download_url(current)
            async with session.get(current, allow_redirects=False) as response:
                if response.status in (301, 302, 303, 307, 308):
                    location = response.headers.get("Location")
                    if not location:
                        raise RuntimeError(
                            "WaveSpeedAI output redirect from "
                            f"{self._url_label(current)} has no Location"
                        )
                    try:
                        current = str(URL(current).join(URL(location)))
                    except ValueError:
                        raise RuntimeError(
                            "WaveSpeedAI output redirect from "
                            f"{self._url_label(current)} has an invalid Location"
                        ) from None
                    continue
                if response.status != 200:
                    raise RuntimeError(
                        "Failed to download WaveSpeedAI output from "
                        f"{self._url_label(current)}: HTTP {response.status}"
                    )
                content_length = response.headers.get("Content-Length")
                if content_length and int(content_length) > MAX_AUDIO_B64_BYTES:
                    raise RuntimeError(
                        f"WaveSpeedAI output too large ({int(content_length)} bytes)"
                    )
                chunks: List[bytes] = []
                total = 0
                async for chunk in response.content.iter_chunked(64 * 1024):
                    total += len(chunk)
                    if total > MAX_AUDIO_B64_BYTES:
                        raise RuntimeError(
                            "WaveSpeedAI output exceeded "
                            f"{MAX_AUDIO_B64_BYTES} byte limit"
                        )
                    chunks.append(chunk)
                return b"".join(chunks)
        raise RuntimeError(
            f"WaveSpeedAI output redirected more than "
            f"{WAVESPEED_MAX_DOWNLOAD_REDIRECTS} times"
        )

    @staticmethod
    def _output_urls(data: Dict[str, Any]) -> List[str]:
        outputs = data.get("outputs")
        if not isinstance(outputs, list):
            outputs = []
        urls = [value for value in outputs if isinstance(value, str) and value]
        if not urls:
            raise RuntimeError("WaveSpeedAI prediction returned no outputs")
        return urls

    async def generate_image(
        self,
        prompt: str,
        model: Optional[str] = None,
        size: str = "1024x1024",
        quality: str = "standard",
        **kwargs,
    ) -> MultimodalResponse:
        """
        Generate images with a WaveSpeedAI model.

        Args:
            prompt: Text prompt for image generation
            model: WaveSpeedAI model id (defaults to "bytedance/seedream-v5.5")
            size: Accepted for interface compatibility and not sent; pass the
                model's own size fields (e.g. ``aspect_ratio``,
                ``resolution``) as keyword arguments instead
            quality: Accepted for interface compatibility and not sent
            **kwargs: Model input fields, sent unchanged. The interface-only
                ``response_format`` and ``style`` arguments are not sent;
                outputs are always returned as URLs, so
                ``response_format="b64_json"`` is rejected

        Returns:
            MultimodalResponse with generated images
        """
        response_format = kwargs.pop("response_format", None)
        kwargs.pop("style", None)
        if response_format not in (None, "url"):
            raise ValueError(
                "WaveSpeedAI returns image outputs as URLs only; "
                f"response_format={response_format!r} is not supported. "
                "Use ImageOutput.save() or get_bytes() to download the image."
            )
        payload: Dict[str, Any] = {"prompt": prompt, **kwargs}
        data = await self._run(model or WAVESPEED_DEFAULT_IMAGE_MODEL, payload)
        images = [ImageOutput(url=url) for url in self._output_urls(data)]
        return MultimodalResponse(
            text=prompt,
            audio=None,
            images=images,
            files=[],
            raw_response=data,
        )

    async def generate_audio(
        self,
        text: str,
        model: Optional[str] = None,
        voice: str = "alloy",
        format: str = "wav",
        *,
        system: Optional[str] = None,
        **kwargs,
    ) -> MultimodalResponse:
        """
        Generate speech with a WaveSpeedAI text-to-speech model.

        Args:
            text: Text to convert to speech
            model: WaveSpeedAI model id (defaults to
                "wavespeed-ai/qwen3-tts/text-to-speech")
            voice: Voice name supported by the model. The SDK-wide default
                "alloy" is not sent, so the model's own default voice is used.
            format: Fallback label for the output format when it cannot be
                inferred from the output URL; the model chooses the container
            system: Not used by WaveSpeedAI models
            **kwargs: Model input fields (e.g. ``language``), sent unchanged

        Returns:
            MultimodalResponse with generated audio. The output file is
            downloaded, so ``audio.data`` is set alongside ``audio.url``.
        """
        send_model = model or WAVESPEED_DEFAULT_AUDIO_MODEL
        payload: Dict[str, Any] = {"text": text}
        if voice and voice != "alloy":
            payload["voice"] = voice
        speed = kwargs.pop("speed", None)
        if speed not in (None, 1.0):
            payload["speed"] = speed
        if self._strip_prefix(send_model) == WAVESPEED_DEFAULT_AUDIO_MODEL:
            # This model requires language and voice; use its documented defaults.
            payload.setdefault("language", "auto")
            payload.setdefault("voice", "Vivian")
        payload.update(kwargs)

        data = await self._run(send_model, payload)
        url = self._output_urls(data)[0]
        suffix = Path(urlparse(url).path).suffix.lstrip(".").lower()
        import base64

        audio_data = base64.b64encode(await self._download(url)).decode("ascii")
        return MultimodalResponse(
            text=text,
            audio=AudioOutput(url=url, data=audio_data, format=suffix or format),
            images=[],
            files=[],
            raw_response=data,
        )

    async def generate_video(
        self,
        prompt: str,
        model: Optional[str] = None,
        image_url: Optional[str] = None,
        duration: Optional[float] = None,
        **kwargs,
    ) -> MultimodalResponse:
        """
        Generate video with a WaveSpeedAI model.

        Args:
            prompt: Text description for the video
            model: WaveSpeedAI model id. Defaults to
                "alibaba/wan-3.0/text-to-video", or
                "alibaba/wan-3.0/image-to-video" when ``image_url`` is given
            image_url: Input image URL, sent as the model's ``image`` field
            duration: Video duration in seconds (model-dependent)
            **kwargs: Model input fields (e.g. ``aspect_ratio``,
                ``resolution``, ``seed``), sent unchanged

        Returns:
            MultimodalResponse with video in videos and files lists
        """
        if model is None:
            model = (
                WAVESPEED_DEFAULT_IMAGE_TO_VIDEO_MODEL
                if image_url
                else WAVESPEED_DEFAULT_VIDEO_MODEL
            )
        payload: Dict[str, Any] = {"prompt": prompt}
        if image_url:
            payload["image"] = image_url
        if duration is not None:
            payload["duration"] = (
                int(duration) if float(duration).is_integer() else duration
            )
        payload.update(kwargs)

        data = await self._run(model, payload)
        files: List[FileOutput] = []
        videos: List[VideoOutput] = []
        for index, url in enumerate(self._output_urls(data)):
            filename = Path(urlparse(url).path).name or f"generated_video_{index}.mp4"
            files.append(
                FileOutput(url=url, data=None, mime_type="video/mp4", filename=filename)
            )
            videos.append(
                VideoOutput(
                    url=url, data=None, mime_type="video/mp4", filename=filename
                )
            )
        return MultimodalResponse(
            text=prompt,
            audio=None,
            images=[],
            files=files,
            videos=videos,
            raw_response=data,
        )


class YirProvider(MediaProvider):
    """Text-to-image and text-to-video jobs on the Yir Standard API."""

    def __init__(self, api_key: Optional[str] = None, timeout: float = 900):
        self._api_key = api_key
        self._timeout = timeout

    @property
    def name(self) -> str:
        return "yir"

    @property
    def supported_modalities(self) -> List[str]:
        return ["image", "video"]

    async def generate_audio(self, *args, **kwargs):
        raise NotImplementedError("Yir supports image and video generation here")

    async def generate_image(
        self,
        prompt: str,
        model: Optional[str] = None,
        size: str = "1024x1024",
        quality: str = "standard",
        **kwargs,
    ) -> MultimodalResponse:
        fmt = kwargs.pop("response_format", "url")
        if fmt not in ("url", "b64_json") or kwargs.pop("style", None):
            raise ValueError("Use url or b64_json and omit style for Yir")
        if size != "1024x1024":
            raise ValueError("Use Yir aspect_ratio and resolution instead of size")
        if quality != "standard":
            kwargs["quality"] = quality
        return await self._run(
            "image", model or "alibaba/z-image-turbo", prompt, kwargs, fmt == "url"
        )

    async def generate_video(
        self,
        prompt: str,
        model: Optional[str] = None,
        image_url: Optional[str] = None,
        duration: Optional[float] = None,
        **kwargs,
    ) -> MultimodalResponse:
        if image_url:
            raise ValueError("This Yir integration supports text-to-video only")
        if duration is not None:
            if not float(duration).is_integer() or duration <= 0:
                raise ValueError("Yir requires a positive whole number of seconds")
            kwargs["duration"] = int(duration)
        return await self._run(
            "video", model or "google/veo-3.1-lite-generate-001", prompt, kwargs, True
        )

    async def _run(self, kind, model, prompt, parameters, include_url):
        import asyncio
        import os
        import aiohttp

        key = self._api_key or os.getenv("YIR_API_KEY")
        if not key:
            raise ValueError("Set YIR_API_KEY or pass a Yir gateway API key")
        if parameters.get("n", 1) != 1:
            raise ValueError("Yir supports one output per call")
        body = {
            "model": model.removeprefix("yir/"),
            "input": {"type": "text", "prompt": prompt},
            "parameters": parameters,
        }
        async with aiohttp.ClientSession(
            timeout=aiohttp.ClientTimeout(total=60), cookie_jar=aiohttp.DummyCookieJar()
        ) as session:
            return await asyncio.wait_for(
                self._job(session, key, kind, body, include_url), self._timeout
            )

    async def _job(self, session, key, kind, body, include_url):
        import asyncio
        import uuid
        import aiohttp
        from agentfield import __version__

        base = "https://gateway.yir.ai/v1"
        headers = {
            "Authorization": f"Bearer {key}",
            "User-Agent": f"agentfield/{__version__}",
        }

        async def post(action, payload, extra):
            async with session.post(
                f"{base}/{kind}s/{action}",
                headers={**headers, **extra},
                json=payload,
                allow_redirects=False,
            ) as response:
                if not 200 <= response.status < 300:
                    raise RuntimeError(f"Yir {action} failed (HTTP {response.status})")
                return await response.json()

        quote = await post("quotes", body, {})
        amount = (quote.get("primary") or {}).get("amount")
        if not quote.get("supply", {}).get("available") or not re.fullmatch(
            r"[0-9]+(?:\.[0-9]+)?", str(amount)
        ):
            raise RuntimeError("Yir could not quote this configuration")
        job = await post(
            "generations",
            {**body, "max_cost": str(amount)},
            {"Idempotency-Key": str(uuid.uuid4())},
        )
        job_id = job.get("id")
        if not isinstance(job_id, str) or not re.fullmatch(r"[A-Za-z0-9_-]+", job_id):
            raise RuntimeError("Invalid Yir job ID")
        while job.get("status") in {"queued", "running", "delivering"}:
            await asyncio.sleep(2)
            try:
                async with session.get(
                    f"{base}/jobs/{job_id}", headers=headers, allow_redirects=False
                ) as response:
                    if response.status == 429 or response.status >= 500:
                        continue
                    if response.status != 200:
                        raise RuntimeError(
                            f"Yir status failed (HTTP {response.status})"
                        )
                    job = await response.json()
            except (
                aiohttp.ClientConnectionError,
                aiohttp.ClientPayloadError,
                asyncio.TimeoutError,
            ):
                continue
        result = job.get("result") or {}
        if (
            job.get("status") != "succeeded"
            or result.get("availability") != "available"
            or not result.get("files")
        ):
            code = (job.get("error") or {}).get("code", job.get("status"))
            raise RuntimeError(
                f"Yir job {job_id} returned no available output ({code})"
            )
        file = result["files"][0]
        mime = file.get("media_type", "")
        if not mime.startswith(kind + "/"):
            raise RuntimeError("Unexpected Yir media type")
        url = file["url"]
        data = await self._download(
            session, url, MAX_VIDEO_BYTES if kind == "video" else 32 * 1024 * 1024
        )
        if kind == "image":
            image = ImageOutput(url=url if include_url else None, b64_json=data)
            return MultimodalResponse(
                text=body["input"]["prompt"], images=[image], raw_response=job
            )
        fields = dict(
            url=url, data=data, mime_type=mime, filename="video." + mime.split("/")[-1]
        )
        return MultimodalResponse(
            text=body["input"]["prompt"],
            videos=[VideoOutput(**fields)],
            files=[FileOutput(**fields)],
            raw_response=job,
        )

    @staticmethod
    async def _download(session, url: str, limit: int) -> str:
        import base64
        from yarl import URL

        # Only download Yir's signed R2 objects. Preserve the signed query bytes.
        target = URL(url, encoded=True)
        if (
            target.scheme != "https"
            or target.user is not None
            or target.port != 443
            or not re.fullmatch(
                r"[a-f0-9]{32}\.r2\.cloudflarestorage\.com", target.raw_host or ""
            )
        ):
            raise RuntimeError("Unexpected Yir output address")
        async with session.get(target, allow_redirects=False) as response:
            if response.status != 200:
                raise RuntimeError(f"Yir download failed (HTTP {response.status})")
            if (response.content_length or 0) > limit:
                raise RuntimeError("Yir output too large")
            data = bytearray()
            async for chunk in response.content.iter_chunked(65536):
                if len(data) + len(chunk) > limit:
                    raise RuntimeError("Yir output too large")
                data.extend(chunk)
            if not data:
                raise RuntimeError("Empty Yir output")
            return base64.b64encode(data).decode("ascii")


# Provider registry for easy access
_PROVIDERS: Dict[str, type] = {
    "fal": FalProvider,
    "litellm": LiteLLMProvider,
    "minimax": MiniMaxProvider,
    "openrouter": OpenRouterProvider,
    "wavespeed": WaveSpeedProvider,
    "yir": YirProvider,
}


def get_provider(name: str, **kwargs) -> MediaProvider:
    """
    Get a media provider instance by name.

    Args:
        name: Provider name ('fal', 'litellm', 'minimax', 'openrouter', 'wavespeed', 'yir')
        **kwargs: Provider-specific initialization arguments

    Returns:
        MediaProvider instance

    Example:
        # Fal provider for Flux
        provider = get_provider("fal", api_key="...")
        result = await provider.generate_image(
            "A sunset over mountains",
            model="fal-ai/flux/dev"
        )

        # LiteLLM provider for DALL-E
        provider = get_provider("litellm")
        result = await provider.generate_image(
            "A sunset over mountains",
            model="dall-e-3"
        )
    """
    if name not in _PROVIDERS:
        raise ValueError(
            f"Unknown provider: {name}. Available: {list(_PROVIDERS.keys())}"
        )
    return _PROVIDERS[name](**kwargs)


def register_provider(name: str, provider_class: type):
    """
    Register a custom media provider.

    Args:
        name: Provider name for lookup
        provider_class: MediaProvider subclass

    Example:
        class ReplicateProvider(MediaProvider):
            ...

        register_provider("replicate", ReplicateProvider)
    """
    if not issubclass(provider_class, MediaProvider):
        raise TypeError("provider_class must be a MediaProvider subclass")
    _PROVIDERS[name] = provider_class
