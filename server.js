require('dotenv').config();
const express = require('express');
const multer = require('multer');
const fs = require('fs');
const path = require('path');
const { GoogleGenAI } = require('@google/genai');

const app = express();
app.use(express.static('public'));

const ai = new GoogleGenAI({ apiKey: process.env.GEMINI_API_KEY });

// Ensure uploads directory exists
const uploadDir = path.join(__dirname, 'uploads');
if (!fs.existsSync(uploadDir)) {
  fs.mkdirSync(uploadDir);
}

// 1. Configure Local Storage with Multer
const storage = multer.diskStorage({
  destination: (req, file, cb) => cb(null, uploadDir),
  filename: (req, file, cb) => {
    const uniqueName = `${Date.now()}-${file.originalname.replace(/\s+/g, '_')}`;
    cb(null, uniqueName);
  },
});

const upload = multer({
  storage,
  limits: { fileSize: 50 * 1024 * 1024 }, // 50 MB limit
  fileFilter: (req, file, cb) => {
    if (file.mimetype.startsWith('image/') || file.mimetype.startsWith('video/')) {
      cb(null, true);
    } else {
      cb(new Error('Only image and video files are allowed.'));
    }
  },
});

function getVerdict(probability) {
  if (probability >= 75) return 'High chance of being AI-generated / Deepfake';
  if (probability >= 40) return 'Uncertain — some AI manipulation signals detected';
  return 'Likely authentic (real media)';
}

// 2. Upload & Detection Endpoint
app.post('/api/detect', upload.single('media'), async (req, res) => {
  if (!req.file) {
    return res.status(400).json({ error: 'No file uploaded.' });
  }

  const filePath = req.file.path;
  const isVideo = req.file.mimetype.startsWith('video/');
  let uploadedFile = null;

  try {
    // Upload local file to Gemini Files API
    uploadedFile = await ai.files.upload({
      file: filePath,
      config: { mimeType: req.file.mimetype },
    });

    // Videos need a few seconds to finish processing on Gemini's servers
    while (uploadedFile.state === 'PROCESSING') {
      await new Promise((resolve) => setTimeout(resolve, 2000));
      uploadedFile = await ai.files.get({ name: uploadedFile.name });
    }

    if (uploadedFile.state === 'FAILED') {
      throw new Error('Gemini failed to process the uploaded media.');
    }

    const prompt = `Analyze this ${isVideo ? 'video' : 'image'} for signs of AI generation or deepfake manipulation (such as unnatural lighting, texture artifacts, face-blending seams, temporal flicker, distorted hands/text, or synthetic audio/lip-sync).
Return ONLY a JSON object with this exact structure:
{
  "aiGeneratedScore": <number from 0 to 100>,
  "deepfakeScore": <number from 0 to 100>,
  "reasoning": "<short 1-2 sentence explanation of the key visual/temporal clues>"
}`;

    const response = await ai.models.generateContent({
      model:'gemini-3.5-flash-lite',
      contents: [
        {
          role: 'user',
          parts: [
            {
              fileData: {
                fileUri: uploadedFile.uri,
                mimeType: uploadedFile.mimeType,
              },
            },
            { text: prompt },
          ],
        },
      ],
      config: {
        responseMimeType: 'application/json',
      },
    });

    const result = JSON.parse(response.text);
    const aiScore = Number(result.aiGeneratedScore) || 0;
    const deepfakeScore = Number(result.deepfakeScore) || 0;
    const overallScore = Math.max(aiScore, deepfakeScore);

    res.json({
      storedFile: req.file.filename,
      mediaType: isVideo ? 'video' : 'image',
      aiGeneratedChance: `${aiScore.toFixed(1)}%`,
      deepfakeChance: `${deepfakeScore.toFixed(1)}%`,
      overallChance: `${overallScore.toFixed(1)}%`,
      verdict: getVerdict(overallScore),
      reasoning: result.reasoning || 'No additional details provided.',
    });
  } catch (error) {
    console.error('Gemini API Error:', error);
    res.status(500).json({ error: error.message || 'Failed to analyze media.' });
  } finally {
    // Clean up temporary file on Gemini's servers (your local copy stays in uploads/)
    if (uploadedFile?.name) {
      ai.files.delete({ name: uploadedFile.name }).catch(() => {});
    }
  }
});

const PORT = process.env.PORT || 3000;
app.listen(PORT, () => console.log(`Server running on http://localhost:${PORT}`));
