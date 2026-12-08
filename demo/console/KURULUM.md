# ScaleLab konsolu: kurulum

ScaleLab konsolu, ScaleLab iş akışlarını tarayıcıdan çalıştırmanızı sağlar: bir iş akışı seçin,
parametrelerini ayarlayın, çalıştırılacak `scalelab` komutunu görün, çalıştırın; çıktıyı,
telemetriyi ve sonucu canlı izleyin. macOS, Linux ve Windows'ta çalışır.

## Bir kez yapılacaklar

### 1. git'i kurun

Zaten kuruluysa bu adımı atlayın (`git --version` bir sürüm yazdırıyorsa kuruludur).

- **macOS:** Terminal'de `git --version` yazın ve geliştirici araçlarını kurma önerisini kabul edin.
- **Linux (Ubuntu/Debian):**
  ```bash
  sudo apt install git
  ```
- **Windows:**
  ```powershell
  winget install --id Git.Git -e
  ```
  ya da git-scm.com adresinden indirin.

### 2. uv'yi kurun

uv, doğru Python sürümünü ve PyTorch dahil tüm kütüphaneleri sizin yerinize kurar.

- **macOS / Linux:**
  ```bash
  curl -LsSf https://astral.sh/uv/install.sh | sh
  ```
- **Windows (PowerShell):**
  ```powershell
  powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
  ```

Ardından **terminali kapatıp yeni bir terminal açın**; böylece `uv` komutu bulunur.

### 3. Kodu indirin

```bash
git clone https://github.com/Argo-Navis-Lab/scalelab
cd scalelab
```

### 4. Herkese açık GPU çalıştırmalarını indirin

312 MB. Yalnızca 10–14 arası iş akışları (90 GPU çalıştırmasının analizleri) için gerekir;
1–9 arası iş akışları bunlar olmadan da çalışır.

- **macOS / Linux:**
  ```bash
  uvx --from huggingface_hub hf download argo-navis-research-laboratory/scalelab-runs --repo-type dataset --local-dir ~/scalelab-runs
  ```
- **Windows (PowerShell):**
  ```powershell
  uvx --from huggingface_hub hf download argo-navis-research-laboratory/scalelab-runs --repo-type dataset --local-dir $HOME\scalelab-runs
  ```

### 5. Konsolu başlatın

`scalelab` klasöründeyken (her sistemde aynı komut):

```bash
uv run python demo/console/server.py
```

İlk açılışta Python ve PyTorch indirilir: birkaç dakika sürer, Linux'ta birkaç GB tutar.
Ardından tarayıcınızda http://127.0.0.1:8770 açılır.

### 6. Konsolda

1. iş akışıyla, **"Küçük bir modeli sıfırdan eğit"** ile başlayın: 2, 4, 5 ve 9. iş akışları onun
eğittiği modelden başlar. Sağ üstteki **EN / TR** düğmesiyle dili değiştirebilirsiniz.
Çıktıdaki her satırın başındaki daire içindeki **!** işaretinin üzerine gelince o satırın ne anlama geldiği
görünür.

Sunucuyu durdurmak için terminalde **Ctrl+C** tuşlarına basın.

## Sonraki her seferde

Bir terminal açın, ardından:

```bash
cd scalelab
uv run python demo/console/server.py
```

## Bir sorun olursa

| Durum | Çözüm |
|---|---|
| "port 8770 is taken" | Başlatma komutuna `--port 8771` ekleyin. |
| 10–14 arası iş akışları çalıştırmaların eksik olduğunu söylüyor | 4. adımı yapın, sonra sunucuyu yeniden başlatın. |
| Tarayıcı açılmadı | http://127.0.0.1:8770 adresine kendiniz gidin. |
| `uv: command not found` | Yeni bir terminal açın; olmazsa 2. adımı tekrarlayın. |
| İlk başlatma uzun sürüyor | Normal: Python ve PyTorch ilk seferde indiriliyor. |

Ayrıntılar (İngilizce): `demo/console/README.md`.
