osascript -e 'quit app "Ollama"'
curl -L -o ~/Downloads/Ollama-darwin.zip https://ollama.com/download/Ollama-darwin.zip
rm -rf /Applications/Ollama.app
ditto -x -k ~/Downloads/Ollama-darwin.zip /Applications
open -a Ollama
sleep 5; ollama --version          # want server version = new one, no "Warning: client version"
ollama list                        # models live in ~/.ollama, kept across upgrade