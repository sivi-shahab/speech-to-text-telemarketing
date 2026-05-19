import argparse
import os
import sys
import requests

DEFAULT_BASE_URL = os.environ.get("API_BASE_URL", "http://localhost:8000")
STT_ENDPOINT = "/api/v1/speech/stt/save"
STT_DOWNLOAD_ENDPOINT = "/api/v1/speech/stt/download"


def post_stt(base_url: str, audio_path: str) -> dict:
	with open(audio_path, "rb") as f:
		files = {"audio_file": (os.path.basename(audio_path), f, "audio/wav")}
		resp = requests.post(base_url + STT_ENDPOINT, files=files, timeout=300)
		resp.raise_for_status()
		return resp.json()


def post_stt_download(base_url: str, audio_path: str, out_path: str) -> str:
	with open(audio_path, "rb") as f:
		files = {"audio_file": (os.path.basename(audio_path), f, "audio/wav")}
		resp = requests.post(base_url + STT_DOWNLOAD_ENDPOINT, files=files, timeout=300)
		resp.raise_for_status()
		with open(out_path, "wb") as out:
			out.write(resp.content)
		return out_path


def main():
	parser = argparse.ArgumentParser(description="Test Speech STT API")
	parser.add_argument("audio", help="Path to audio file (wav/mp3/m4a/etc.)")
	parser.add_argument("--base-url", default=DEFAULT_BASE_URL, help="API base URL, default: %(default)s")
	parser.add_argument("--download", action="store_true", help="Test download endpoint and save transcription to file")
	parser.add_argument("--out", default="transcription.txt", help="Output path for --download, default: %(default)s")
	args = parser.parse_args()

	if not os.path.isfile(args.audio):
		print(f"Audio file not found: {args.audio}", file=sys.stderr)
		sys.exit(1)

	try:
		if args.download:
			out_path = post_stt_download(args.base_url, args.audio, args.out)
			print(f"Saved transcription to: {out_path}")
		else:
			data = post_stt(args.base_url, args.audio)
			print(data)
	except requests.HTTPError as e:
		print(f"HTTP error: {e.response.status_code} {e.response.text}", file=sys.stderr)
		sys.exit(2)
	except Exception as e:
		print(f"Error: {e}", file=sys.stderr)
		sys.exit(3)


if __name__ == "__main__":
	main()
