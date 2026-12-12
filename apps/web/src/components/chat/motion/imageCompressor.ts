"use client";

export interface CompressedImageResult {
  dataUrl: string;
  width: number;
  height: number;
  originalBytes: number;
  compressedBytes: number;
  mimeType: "image/jpeg";
}

const DEFAULT_MAX_EDGE = 1600;
const DEFAULT_TARGET_BYTES = 1_000_000; // ~1 MB target

function estimateBase64Bytes(dataUrl: string): number {
  const comma = dataUrl.indexOf(",");
  const b64 = comma >= 0 ? dataUrl.slice(comma + 1) : dataUrl;
  return Math.floor((b64.length * 3) / 4);
}

/**
 * Compresses any uploaded image directly in the browser before network upload:
 * - Scales longest edge to <= 1600px
 * - Encodes adaptive JPEG quality down to ~1 MB without blocking UI thread
 */
export async function compressImageForVision(
  file: Blob,
  maxEdge = DEFAULT_MAX_EDGE,
  targetBytes = DEFAULT_TARGET_BYTES
): Promise<CompressedImageResult> {
  const originalBytes = file.size || 0;

  const objectUrl = URL.createObjectURL(file);
  try {
    const img = await new Promise<HTMLImageElement>((resolve, reject) => {
      const el = new Image();
      el.onload = () => resolve(el);
      el.onerror = () => reject(new Error("Could not decode uploaded image"));
      el.src = objectUrl;
    });

    const srcW = img.naturalWidth || img.width || 1024;
    const srcH = img.naturalHeight || img.height || 1024;
    const scale = Math.min(1, maxEdge / Math.max(srcW, srcH));
    const dstW = Math.max(1, Math.round(srcW * scale));
    const dstH = Math.max(1, Math.round(srcH * scale));

    const canvas = document.createElement("canvas");
    canvas.width = dstW;
    canvas.height = dstH;
    const ctx = canvas.getContext("2d");
    if (!ctx) {
      throw new Error("Canvas 2D context unavailable");
    }
    ctx.imageSmoothingEnabled = true;
    ctx.imageSmoothingQuality = "high";
    ctx.drawImage(img, 0, 0, dstW, dstH);

    let dataUrl = "";
    let bytes = Number.MAX_SAFE_INTEGER;
    for (const quality of [0.86, 0.76, 0.66, 0.56, 0.46]) {
      dataUrl = canvas.toDataURL("image/jpeg", quality);
      bytes = estimateBase64Bytes(dataUrl);
      if (bytes <= targetBytes) break;
    }

    return {
      dataUrl,
      width: dstW,
      height: dstH,
      originalBytes,
      compressedBytes: bytes,
      mimeType: "image/jpeg",
    };
  } finally {
    URL.revokeObjectURL(objectUrl);
  }
}
