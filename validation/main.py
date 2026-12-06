import cv2
import os

folders = ["train", "val", "test"]

output = "processed"
os.makedirs(output, exist_ok=True)
for folder in folders:
    files = os.listdir(folder) 
    
    for file in files:
        path = os.path.join(folder, file)
        image = cv2.imread(path)

        if image is None:
            continue
        gray=cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        filtered = cv2.medianBlur(gray, 5)
        difference = cv2.absdiff(gray, filtered)
        noise_level = difference.mean()
        
        if noise_level > 5:
            clean = cv2.fastNlMeansDenoising(gray, None, 20, 7, 21)
            print(file, "Noise filter Applied")
        else:
            clean = gray
            print(file, "No Noise filter Needed")
        blur_level = cv2.Laplacian(clean, cv2.CV_64F).var()
        if blur_level < 100:
            blur = cv2.GaussianBlur(clean, (5, 5), 0)
            clean = cv2.addWeighted(clean,2,blur,-1,0)
            print(file, "blurry")
    
        binary=cv2.threshold(clean,127,255,cv2.THRESH_BINARY)[1]
        name=binary[150:190,280:830]
        id_number = binary[235:275, 280:830]
        birth_date = binary[320:360, 280:830]
        expiry_date = binary[405:445, 280:830]
        card_folder=os.path.join(output,folder,file[:-4])
        os.makedirs(card_folder, exist_ok=True) 
        
        name_resized=cv2.resize(name,None,fx=2,fy=2)
        id_resized=cv2.resize(id_number,None,fx=2,fy=2)
        birth_resized=cv2.resize(birth_date,None,fx=2,fy=2)
        expiry_resized=cv2.resize(expiry_date,None,fx=2,fy=2)
        
        
        
        

        cv2.imwrite(os.path.join(card_folder, "name.png"), name_resized)
        cv2.imwrite(os.path.join(card_folder, "id_number.png"), id_resized)
        cv2.imwrite(os.path.join(card_folder, "birth_date.png"), birth_resized)
        cv2.imwrite(os.path.join(card_folder, "expiry_date.png"), expiry_resized)

    
    




    cv2.imshow(file, image)
    cv2.imshow("before",gray)
    cv2.imshow("after",clean)
    cv2.waitKey(1)
    cv2.destroyAllWindows() 
    
    
    
    
    
    
    
    




