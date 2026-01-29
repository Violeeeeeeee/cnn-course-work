import torch
from torch.utils.data import Dataset
import numpy as np
import cv2
import os
import glob

class InfraredDataset(Dataset):
    def __init__(self, root_dir, img_folder='Vehicules512', label_folder='Annotations512', img_size=(512, 512), transform=None):
        """
        root_dir: шлях до папки з даними (наприклад, dataset/512)
        img_folder: назва папки з картинками
        label_folder: назва папки з txt анотаціями
        """
        self.root_dir = root_dir
        self.img_size = img_size
        self.transform = transform

        self.img_dir = os.path.join(root_dir, img_folder)
        self.label_dir = os.path.join(root_dir, label_folder)

        if not os.path.exists(self.img_dir):
            raise FileNotFoundError(f"Image dir not found: {self.img_dir}")
        if not os.path.exists(self.label_dir):
            raise FileNotFoundError(f"Label dir not found: {self.label_dir}")

        self.samples = []
        self._load_annotations()

    def _load_annotations(self):
        # Шукаємо .txt файли замість .xml
        txt_files = sorted(glob.glob(os.path.join(self.label_dir, '*.txt')))

        if len(txt_files) == 0:
            print(f"[WARNING] No TXT files found in {self.label_dir}")
            return

        print(f"Parsing {len(txt_files)} TXT files from {self.label_dir}...")

        found_count = 0

        for txt_file in txt_files:
            try:
                file_id = os.path.splitext(os.path.basename(txt_file))[0]

                # VEDAI зображення зазвичай .png
                img_path = os.path.join(self.img_dir, file_id + '_ir.png')
                if not os.path.exists(img_path):
                    # Спробуємо .jpg як запасний варіант
                    img_path = os.path.join(self.img_dir, file_id + '.jpg')

                if not os.path.exists(img_path):
                    continue

                # Читаємо координати з файлу
                objects_data = []
                with open(txt_file, 'r') as f:
                    lines = f.readlines()
                    for line in lines:
                        parts = line.strip().split()
                        if len(parts) < 2:
                            continue

                        # VEDAI формат: cx cy ...
                        cx = float(parts[0])
                        cy = float(parts[1])

                        objects_data.append([cx, cy])

                # Для VEDAI розмір фіксований, але щоб не ламати логіку, читаємо або хардкодимо
                # Читання кожного файлу може бути повільним, тому якщо ми знаємо що це VEDAI 512:
                img_height, img_width = 512, 512
                # Якщо раптом треба точно читати розмір (розкоментуй, якщо будуть помилки розміру):
                # temp_img = cv2.imread(img_path)
                # if temp_img is not None:
                #    img_height, img_width = temp_img.shape[:2]

                if len(objects_data) > 0:
                    self.samples.append({
                        'img_path': img_path,
                        'objects': objects_data,
                        'orig_size': (img_width, img_height)
                    })
                    found_count += 1

            except Exception as e:
                print(f"[ERROR] Failed to parse {txt_file}: {e}")
                continue

        print(f"Successfully loaded {found_count} samples.")

    def create_heatmap(self, centers, img_size, sigma=3):
        # Генерує цільову карту (heatmap) з гаусіанами в центрах об'єктів
        heatmap = np.zeros(img_size, dtype=np.float32)
        for cx, cy in centers:
            x, y = int(cx), int(cy)
            if 0 <= x < img_size[1] and 0 <= y < img_size[0]:
                ul = [int(x - 3 * sigma), int(y - 3 * sigma)]
                br = [int(x + 3 * sigma + 1), int(y + 3 * sigma + 1)]

                size_x = br[0] - ul[0]
                size_y = br[1] - ul[1]

                if size_x > 0 and size_y > 0:
                    g_x = np.arange(0, size_x, 1, float)
                    g_y = np.arange(0, size_y, 1, float)
                    g_x0 = (size_x - 1) / 2.0
                    g_y0 = (size_y - 1) / 2.0
                    g_x -= g_x0
                    g_y -= g_y0
                    img_g_x, img_g_y = np.meshgrid(g_x, g_y)
                    kernel = np.exp(-(img_g_x**2 + img_g_y**2) / (2 * sigma**2))

                    img_ul = [max(0, ul[0]), max(0, ul[1])]
                    img_br = [min(img_size[1], br[0]), min(img_size[0], br[1])]
                    kernel_ul = [max(0, -ul[0]), max(0, -ul[1])]
                    kernel_br = [size_x - max(0, br[0] - img_size[1]), size_y - max(0, br[1] - img_size[0])]

                    current_slice = heatmap[img_ul[1]:img_br[1], img_ul[0]:img_br[0]]
                    kernel_slice = kernel[kernel_ul[1]:kernel_br[1], kernel_ul[0]:kernel_br[0]]

                    np.maximum(current_slice, kernel_slice, out=current_slice)
        return heatmap

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]

        img = cv2.imread(sample['img_path'], cv2.IMREAD_GRAYSCALE) # Читаємо як ЧБ для ІЧ
        if img is None:
            # Заглушка, якщо файл битий
            img = np.zeros((self.img_size[0], self.img_size[1]), dtype=np.uint8)

        # Отримуємо оригінальні розміри для масштабування координат
        # (хоча для VEDAI 512 -> 512 масштаб буде 1.0)
        orig_w, orig_h = sample['orig_size']

        scale_x = self.img_size[1] / orig_w
        scale_y = self.img_size[0] / orig_h

        scaled_centers = []
        for cx, cy in sample['objects']:
            scaled_centers.append([cx * scale_x, cy * scale_y])

        # Ресайз зображення
        img = cv2.resize(img, (self.img_size[1], self.img_size[0]))
        img = img.astype(np.float32) / 255.0

        # Генерація хітмапи вже на ресайзнутих координатах
        heatmap = self.create_heatmap(scaled_centers, self.img_size, sigma=3)

        img_tensor = torch.from_numpy(img).float().unsqueeze(0)
        heatmap_tensor = torch.from_numpy(heatmap).float().unsqueeze(0)

        return img_tensor, heatmap_tensor
