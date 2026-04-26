import os
import torch
from ai_model import ModelManager

def start_mega_training():
    mgr = ModelManager()
    mgr.load_or_create()

    # DARSLAR TO'PLAMI: 1-MODUL (Poydevor)
    lessons = [
        # 1. Alifbo va Tovushlar
        "O'zbek alifbosida 29 ta harf bor. Unlilar: a, o, i, u, e, o'. Undoshlar: b, d, f, g, h, j, k, l, m, n, p, q, r, s, t, v, x, y, z, sh, ch, ng, g'. Harflar birlashib bo'g'in hosil qiladi.",
        
        # 2. Bo'g'in ko'chirish
        "So'zlar bo'g'inlarga bo'linadi. Masalan: bi-lim, mak-tab, o'-quv-chi. Satrdan satrga ko'chirishda bo'g'in qoidasiga amal qilinadi. Bitta harf satrda qoldirilmaydi.",
        
        # 3. Ot (Narsa nomi)
        "Ot turkumi narsalarning nomini bildiradi. Kim? nima? so'rog'iga javob bo'ladi. Masalan: daftar, o'qituvchi, shahar, kompyuter. Otlar turdosh va atoqli bo'ladi.",
        
        # 4. Sifat (Belgi)
        "Sifat narsaning belgisini, rangini, shaklini bildiradi. Qanday? qanaqa? so'rog'iga javob bo'ladi. Masalan: aqlli bola, qizil olma, katta bino, shirin meva.",
        
        # 5. Son (Miqdor)
        "Son narsaning miqdorini va tartibini bildiradi. Nechta? qancha? nechanchi? so'rog'iga javob bo'ladi. Masalan: beshta kitob, o'ninchi sinf, ko'p foydalanuvchi.",
        
        # 6. Fe'l (Harakat)
        "Fe'l shaxs yoki narsaning harakatini bildiradi. Nima qildi? nima qilyapti? so'rog'iga javob beradi. Masalan: yozdi, o'qiyapti, ishlaydi, o'rganadi. Fe'l gapning kesimi bo'ladi.",
        
        # 7. Zamonlar (O'tgan zamon)
        "O'tgan zamon harakatning nutq so'zlanib turgan vaqtdan oldin bajarilganini bildiradi. Qo'shimchasi: -di. Masalan: Men kod yozdim. U darsni tugatdi.",
        
        # 8. Zamonlar (Hozirgi zamon)
        "Hozirgi zamon harakatning ayni vaqtda bajarilayotganini bildiradi. Qo'shimchasi: -yapti, -moqda. Masalan: Bekzod modelni o'qityapti. Madina dars o'tmoqda.",
        
        # 9. Zamonlar (Kelasi zamon)
        "Kelasi zamon harakatning kelajakda bajarilishini bildiradi. Qo'shimchasi: -ajak, -ar, -moqchi. Masalan: Men dasturchi bo'laman. Biz yangi loyiha boshlamoqchimiz.",
        
        # 10. Egalik qo'shimchalari
        "Narsaning kimga tegishli ekanini bildiradi. Mening kitobim (-im), sening kitobing (-ing), uning kitobi (-i), bizning kitobimiz (-imiz), sizning kitobingiz (-ingiz).",
        
        # 11. Kelishiklar: Bosh kelishik
        "Bosh kelishikda qo'shimcha bo'lmaydi. Kim? nima? so'rog'iga javob bo'ladi. Masalan: Maktab, Bola, Quyosh. Bu gapda ega vazifasini bajaradi.",
        
        # 12. Kelishiklar: Qaratqich
        "Qaratqich kelishigi -ning qo'shimchasi orqali yasaladi. Kimning? nimaning? so'rog'iga javob bo'ladi. Masalan: Maktabning bog'i, Kitobning varag'i.",
        
        # 13. Kelishiklar: Tushum
        "Tushum kelishigi -ni qo'shimchasi orqali yasaladi. Kimni? nimani? so'rog'iga javob bo'ladi. Masalan: Kitobni o'qidim, Kompyuterni yoqdim.",
        
        # 14. Kelishiklar: Jo'nalish
        "Jo'nalish kelishigi -ga, -ka, -qa qo'shimchasi orqali yasaladi. Qayerga? kimga? so'rog'iga javob bo'ladi. Masalan: Uyga boraman, Ustozga aytdim.",
        
        # 15. Kelishiklar: O'rin-payt
        "O'rin-payt kelishigi -da qo'shimchasi orqali yasaladi. Qayerda? qachon? so'rog'iga javob bo'ladi. Masalan: Shaharda yashayman, Soat beshda kelaman.",
        
        # 16. Kelishiklar: Chiqish
        "Chiqish kelishigi -dan qo'shimchasi orqali yasaladi. Qayerdan? kimdan? so'rog'iga javob bo'ladi. Masalan: Vodiydan keldim, Do'stimdan oldim.",
        
        # 17. Gap qurilishi (Ega + Kesim)
        "Sodda gapda kamida bitta ega va bitta kesim bo'ladi. Masalan: Quyosh chiqdi. Bu yerda Quyosh - ega, chiqdi - kesim. Gap oxirida nuqta qo'yiladi.",
        
        # 18. So'roq gaplar
        "So'roq gap ma'lumot olish uchun ishlatiladi. So'roq yuklamalari: -mi, -chi. Masalan: Keldingizmi? Kitobingiz qani? Gap oxirida so'roq belgisi (?) qo'yiladi.",
        
        # 19. Buyruq gaplar
        "Harakatni bajarishga undov, buyruq yoki iltimosni bildiradi. Masalan: Tezroq yozing. Kitobni oching. To'xtang! Gap oxirida nuqta yoki undov qo'yiladi.",
        
        # 20. Lug'at boyligi: Sinonimlar
        "Ma'nodosh so'zlar nutqni boyitadi. Chiroyli - go'zal - xushro'y. Katta - ulkan - azim. Tez - jadal - ildam. Aqlli - dono - zakovatli."
    ]

    print(f"🧬 Mega-Training boshlandi! 1-Modul yuklanmoqda...")

    for num, lesson in enumerate(lessons, 1):
        print(f"\n--- {num}-DARS ISHLANMOQDA ---")
        # Har bir darsni chuqurroq o'rganishi uchun iteratsiyani oshiramiz
        mgr.train_on_text(lesson, iterations=1200)
        print(f"✅ {num}-dars yakunlandi.")

    print("\n🎉 1-Modul muvaffaqiyatli tugatildi! Model endi til asoslarini biladi.")
    mgr.info()

if __name__ == "__main__":
    start_mega_training()