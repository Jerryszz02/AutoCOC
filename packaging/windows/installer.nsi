Unicode true
RequestExecutionLevel user
Name "AutoCOC 1.0.0"
OutFile "AutoCOC-1.0.0-windows-x64-setup.exe"
InstallDir "$LOCALAPPDATA\Programs\AutoCOC"
SetCompressor /SOLID lzma
VIProductVersion "1.0.0.0"
VIAddVersionKey "ProductName" "AutoCOC"
VIAddVersionKey "FileDescription" "AutoCOC 安装程序"
VIAddVersionKey "FileVersion" "1.0.0"
VIAddVersionKey "LegalCopyright" "AutoCOC contributors"
!include "MUI2.nsh"
!include "x64.nsh"
!define MUI_ICON "castle.ico"
!define MUI_UNICON "castle.ico"
!define UNKEY "Software\Microsoft\Windows\CurrentVersion\Uninstall\AutoCOC"
!insertmacro MUI_PAGE_WELCOME
!insertmacro MUI_PAGE_INSTFILES
!define MUI_FINISHPAGE_RUN "$INSTDIR\AutoCOC.exe"
!insertmacro MUI_PAGE_FINISH
!insertmacro MUI_UNPAGE_CONFIRM
!insertmacro MUI_UNPAGE_INSTFILES
!insertmacro MUI_LANGUAGE "SimpChinese"

Function .onInit
  ${If} ${Not} ${RunningX64}
    MessageBox MB_ICONSTOP "需要 64 位 Windows。"
    Abort
  ${EndIf}
FunctionEnd

Section
  SetOutPath "$INSTDIR"
  File /r "dist\AutoCOC\*"
  WriteUninstaller "$INSTDIR\Uninstall.exe"
  CreateShortcut "$SMPROGRAMS\AutoCOC.lnk" "$INSTDIR\AutoCOC.exe"
  CreateShortcut "$DESKTOP\AutoCOC.lnk" "$INSTDIR\AutoCOC.exe"
  WriteRegStr HKCU "${UNKEY}" "DisplayName" "AutoCOC"
  WriteRegStr HKCU "${UNKEY}" "DisplayVersion" "1.0.0"
  WriteRegStr HKCU "${UNKEY}" "DisplayIcon" "$INSTDIR\AutoCOC.exe"
  WriteRegStr HKCU "${UNKEY}" "InstallLocation" "$INSTDIR"
  WriteRegStr HKCU "${UNKEY}" "UninstallString" '"$INSTDIR\Uninstall.exe"'
  WriteRegDWORD HKCU "${UNKEY}" "NoModify" 1
  WriteRegDWORD HKCU "${UNKEY}" "NoRepair" 1
SectionEnd

Section "Uninstall"
  Delete "$SMPROGRAMS\AutoCOC.lnk"
  Delete "$DESKTOP\AutoCOC.lnk"
  DeleteRegKey HKCU "${UNKEY}"
  !include "remove.nsh"
  Delete "$INSTDIR\Uninstall.exe"
  RMDir "$INSTDIR"
SectionEnd
