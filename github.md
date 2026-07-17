清空暂存区
git reset


你想回退到无提交状态，删除这次提交
git update-ref -d HEAD


git add myfolder/
git commit -m "更新 myfolder 文件夹内容"
git push origin main


场景 1：提交并推送
# 开发完成一个新功能
git add .
git commit -m "feat: 新增用户注册接口"
git push origin main  # 推送到远程仓库

场景 2：提交并修改
# 提交后发现漏了一个文件
git add 漏掉的文件
git commit --amend --no-edit  # 追加文件到上次提交
# 或者修改提交信息
git commit --amend -m "feat: 新增用户注册接口（修复参数验证）"