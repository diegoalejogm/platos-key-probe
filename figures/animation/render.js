// Render an animation page (window.draw(t)) to an MP4 for Twitter: 1920x1080, 30 fps, H.264.
// Usage: node figures/animation/render.js figures/animation/overview.html figures/animation/overview.mp4 40
const { chromium } = require("playwright");
const { spawn } = require("child_process");
const path = require("path");

(async () => {
  const [page_, out, secs = "18"] = process.argv.slice(2);
  const fps = 30, frames = Math.round(Number(secs) * fps);
  const ff = spawn("ffmpeg", ["-y", "-loglevel", "error", "-f", "image2pipe", "-framerate", String(fps), "-i", "-",
    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", "-preset", "slow", "-movflags", "+faststart", out], { stdio: ["pipe", "inherit", "inherit"] });
  const browser = await chromium.launch();
  const page = await browser.newPage({ viewport: { width: 1920, height: 1080 } });
  await page.goto("file://" + path.resolve(page_));
  await page.waitForTimeout(1500);  // fonts
  for (let i = 0; i < frames; i++) {
    await page.evaluate(t => window.draw(t), i / fps);
    ff.stdin.write(await page.screenshot({ type: "png" }));
  }
  ff.stdin.end();
  await browser.close();
  await new Promise(r => ff.on("close", r));
  console.log(out, frames, "frames");
})();
