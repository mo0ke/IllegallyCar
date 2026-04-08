"""
自动下载负样本图片（光线条纹/减速带/路面接缝/刹车痕）
支持 Pixabay 和 Unsplash
"""

import os
import time
import requests
from typing import List, Dict
from pathlib import Path

# ==================== 配置区域 ====================

# Pixabay API Key（必填，免费注册）
PIXABAY_API_KEY = "55340922-e7b464258148d1dec93f38d81"  # 去 https://pixabay.com/api/docs/ 获取

# Unsplash Access Key（可选，不填则只用 Pixabay）
UNSPLASH_ACCESS_KEY = ""  # 去 https://unsplash.com/developers 获取

# 下载设置
SAVE_DIR = "negative_samples"  # 保存目录
MIN_WIDTH = 640                # 最小图片宽度
MAX_COUNT_PER_KEYWORD = 50     # 每个关键词最多下载数量

# 搜索关键词配置
KEYWORDS = {
    "light_stripe": [
        "light stripe road", "sunlight shadow road", "tree shadow road",
        "street light shadow", "sun streak pavement"
    ],
    "speed_bump": [
        "speed bump road", "rumble strip road", "road hump",
        "yellow speed bump", "asphalt speed bump"
    ],
    "road_joint": [
        "road crack", "pavement joint", "asphalt crack",
        "road expansion joint", "concrete road joint"
    ],
    "brake_mark": [
        "brake mark asphalt", "tire skid mark", "road skid mark",
        "brake trace road", "rubber mark pavement"
    ]
}

# ==================== Pixabay 下载器 ====================

class PixabayDownloader:
    def __init__(self, api_key: str):
        self.api_key = api_key
        self.base_url = "https://pixabay.com/api/"
    
    def search(self, query: str, per_page: int = 50, page: int = 1) -> List[Dict]:
        """搜索图片"""
        params = {
            "key": self.api_key,
            "q": query,
            "image_type": "photo",
            "category": "transportation",
            "min_width": MIN_WIDTH,
            "per_page": min(per_page, 200),
            "page": page,
            "safesearch": "true"
        }
        
        try:
            response = requests.get(self.base_url, params=params, timeout=30)
            response.raise_for_status()
            data = response.json()
            return data.get("hits", [])
        except Exception as e:
            print(f"  ❌ Pixabay 搜索失败: {e}")
            return []
    
    def download(self, url: str, save_path: str) -> bool:
        """下载单张图片"""
        try:
            response = requests.get(url, timeout=30)
            response.raise_for_status()
            with open(save_path, 'wb') as f:
                f.write(response.content)
            return True
        except Exception as e:
            print(f"    下载失败: {e}")
            return False


# ==================== Unsplash 下载器（可选）====================

class UnsplashDownloader:
    def __init__(self, access_key: str):
        self.access_key = access_key
        self.base_url = "https://api.unsplash.com"
    
    def search(self, query: str, per_page: int = 30, page: int = 1) -> List[Dict]:
        """搜索图片"""
        if not self.access_key:
            return []
        
        headers = {"Authorization": f"Client-ID {self.access_key}"}
        params = {
            "query": query,
            "per_page": min(per_page, 30),
            "page": page,
            "orientation": "landscape"
        }
        
        try:
            response = requests.get(
                f"{self.base_url}/search/photos",
                headers=headers,
                params=params,
                timeout=30
            )
            response.raise_for_status()
            data = response.json()
            return data.get("results", [])
        except Exception as e:
            print(f"  ❌ Unsplash 搜索失败: {e}")
            return []
    
    def download(self, url: str, save_path: str) -> bool:
        """下载图片（Unsplash 需要 User-Agent）"""
        headers = {
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"
        }
        try:
            response = requests.get(url, headers=headers, timeout=30)
            response.raise_for_status()
            with open(save_path, 'wb') as f:
                f.write(response.content)
            return True
        except Exception as e:
            return False


# ==================== 主程序 ====================

def main():
    # 创建保存目录
    save_dir = Path(SAVE_DIR)
    save_dir.mkdir(exist_ok=True)
    
    # 初始化下载器
    pixabay = PixabayDownloader(PIXABAY_API_KEY)
    unsplash = UnsplashDownloader(UNSPLASH_ACCESS_KEY) if UNSPLASH_ACCESS_KEY else None
    
    # 统计
    total_downloaded = 0
    
    print("=" * 60)
    print("🔍 开始下载负样本图片")
    print(f"📁 保存目录: {save_dir.absolute()}")
    print("=" * 60)
    
    for category, queries in KEYWORDS.items():
        category_dir = save_dir / category
        category_dir.mkdir(exist_ok=True)
        
        print(f"\n📂 类别: {category}")
        
        for query in queries:
            print(f"  🔎 搜索: {query}")
            
            # 1. Pixabay 搜索下载
            hits = pixabay.search(query, per_page=MAX_COUNT_PER_KEYWORD)
            for idx, img in enumerate(hits):
                # 取中等尺寸的图片（避免太大）
                img_url = img.get("webformatURL") or img.get("largeImageURL")
                if not img_url:
                    continue
                
                img_id = img.get("id", idx)
                save_path = category_dir / f"pixabay_{query.replace(' ', '_')}_{img_id}.jpg"
                
                if save_path.exists():
                    continue
                
                if pixabay.download(img_url, save_path):
                    total_downloaded += 1
                    print(f"    ✅ 下载: {save_path.name}")
                time.sleep(0.3)  # 礼貌延迟
            
            # 2. Unsplash 补充下载（如果可用）
            if unsplash:
                results = unsplash.search(query, per_page=20)
                for idx, img in enumerate(results):
                    img_url = img.get("urls", {}).get("regular")
                    if not img_url:
                        continue
                    
                    img_id = img.get("id", idx)
                    save_path = category_dir / f"unsplash_{query.replace(' ', '_')}_{img_id}.jpg"
                    
                    if save_path.exists():
                        continue
                    
                    if unsplash.download(img_url, save_path):
                        total_downloaded += 1
                        print(f"    ✅ 下载: {save_path.name}")
                    time.sleep(0.3)
    
    print("\n" + "=" * 60)
    print(f"✅ 下载完成！共下载 {total_downloaded} 张图片")
    print(f"📁 保存位置: {save_dir.absolute()}")
    print("=" * 60)
    
    # 打印目录结构
    print("\n📊 目录结构:")
    for category in KEYWORDS.keys():
        category_dir = save_dir / category
        if category_dir.exists():
            count = len(list(category_dir.glob("*.jpg")))
            print(f"   {category}/ : {count} 张")


if __name__ == "__main__":
    main()